"""Fine-tuned (XLM-RoBERTa-large) and LLM (Qwen2.5-14B-Instruct) detectors. One GPU worker: DATA=domains_cv.csv.gz python strong_worker.py <shard> <n_shards>.
STAGES=llm,source,ceiling selects the jobs; BALANCE=1 repeats the rarer class (used for the cells with human legitimate messages). Jobs are saved one by one, so a stopped run resumes where it ended."""
import os, sys, glob, time, json, gc, traceback
import numpy as np, pandas as pd, torch
from sklearn.metrics import matthews_corrcoef
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer
SH, N = int(sys.argv[1]), int(sys.argv[2]); E = os.environ; SMOKE = "SMOKE" in E; T0 = time.time()
DATA, OUT, PREV = E["DATA"], E.get("OUT", "/kaggle/working/out"), E.get("PREV", "/kaggle/input")
FT, LLM = E.get("FT", "FacebookAI/xlm-roberta-large"), E.get("LLM", "Qwen/Qwen2.5-14B-Instruct")
HOURS = float(E.get("HOURS", 8)); STAGES = E.get("STAGES", "llm,source,ceiling").split(",")
EPOCHS, LR, BS, MAXLEN = 4, 1e-5, 16, 256            # fixed in advance, never tuned on a target
DEV = "cuda" if torch.cuda.is_available() else "cpu"; AMP = DEV == "cuda"; MAIN = "v2_nolinks"
os.makedirs(OUT, exist_ok=True)
D = pd.read_csv(DATA, keep_default_na=False, dtype=str); D["label"] = D.label.astype(int)
SRC = {k: g.reset_index(drop=True) for k, g in D[D.side == "src"].groupby(["cell", "domain"])}
TGT = {k: g.reset_index(drop=True) for k, g in D[D.side == "tgt"].groupby(["cell", "domain"])}
done = {os.path.basename(p) for r in (OUT, PREV) for p in glob.glob(f"{r}/**/*.npz", recursive=True)}
log = lambda *a: print(f"[gpu{SH} {(time.time() - T0) / 60:.0f}min]", *a, flush=True)
fname = lambda *k: "__".join(k).replace("|", "+") + ".npz"
def save(name, **a): np.savez_compressed(f"{OUT}/tmp{SH}.npz", **a); os.replace(f"{OUT}/tmp{SH}.npz", f"{OUT}/{name}")

def batches(texts, bs, rng=None):
    o = np.argsort([len(t) + (rng.rand() * 40 if rng else 0) for t in texts]); b = [o[i:i + bs] for i in range(0, len(o), bs)]
    if rng: rng.shuffle(b)
    return b

def halving(f, b):
    """Run f on a batch; if the GPU is out of memory, run its halves instead. Scores do not depend on the batch size."""
    try: f(b); return
    except torch.OutOfMemoryError:
        if len(b) == 1: raise
    gc.collect(); torch.cuda.empty_cache(); h = len(b) // 2; halving(f, b[:h]); halving(f, b[h:])   # outside except: frees the failed tensors

def ft_tools():
    tok = AutoTokenizer.from_pretrained(FT)
    enc = lambda x: tok(x, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(DEV)
    def fresh(seed): torch.manual_seed(seed); return AutoModelForSequenceClassification.from_pretrained(FT, num_labels=2, ignore_mismatched_sizes=True).float().to(DEV)
    def fit(m, x, y, epochs, seed):
        rng = np.random.RandomState(seed); torch.manual_seed(seed); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
        sc = torch.amp.GradScaler(enabled=AMP); n = epochs * -(-len(x) // BS); w = max(1, n // 10); s = 0; m.train()
        for _ in range(epochs):
            for b in batches(x, BS, rng):
                for g in opt.param_groups: g["lr"] = LR * min((s + 1) / w, (n - s) / max(1, n - w))
                for q in (b[:8], b[8:]):                       # two halves, one update: the same gradient as a batch of 16, half the memory
                    if not len(q): continue
                    with torch.autocast(DEV, torch.float16 if AMP else torch.bfloat16, enabled=AMP): loss = m(**enc([x[i] for i in q]), labels=torch.tensor(y[q], device=DEV)).loss * len(q) / len(b)
                    sc.scale(loss).backward()
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); sc.step(opt); sc.update(); opt.zero_grad(); s += 1
        return m
    @torch.no_grad()
    def score(m, x):
        m.eval(); s = np.empty(len(x), np.float32)
        for b in batches(x, 64):
            with torch.autocast(DEV, torch.float16 if AMP else torch.bfloat16, enabled=AMP): z = m(**enc([x[i] for i in b])).logits
            s[b] = z.float().softmax(-1)[:, 1].cpu().numpy()
        assert np.isfinite(s).all(); return s
    def train(x, y, seed):
        """Large encoders sometimes collapse to one class. Detected on the TRAINING messages only; then retried with a new seed."""
        for t in range(int(E.get("TRIES", 3))):
            m = None; m = fit(fresh(seed + 100 * t), x, y, EPOCHS, seed + 100 * t); q = matthews_corrcoef(y, score(m, x) >= 0.5)
            if q > 0.5 or SMOKE: break
            log("collapsed, retry", t + 1, round(q, 2))
        return m, q, t
    return fit, score, train

def job_source(cell, a):
    fit, score, train = FTT; s = SRC[cell, a]
    if "BALANCE" in E:                                 # repeat messages of the rarer class until both classes have the same weight
        n = s.label.value_counts(); k = n.idxmin(); s = pd.concat([s, s[s.label == k].sample(n.max() - n.min(), replace=n.max() > 2 * n.min(), random_state=0)], ignore_index=True)
        assert s.label.value_counts().nunique() == 1
    m, q, t = train(list(s.text), s.label.values, 0)
    names = [d for c, d in TGT if c == cell and d != a]; r = {f"naive|{b}": score(m, list(TGT[cell, b].text)) for b in names}
    if cell == MAIN:
        st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        for b in names:
            g = TGT[cell, b]
            for how, fold in (("scenario", 0), ("scenario", 1), ("scenario", 2), ("random", 0)):   # random folds are exchangeable, one is enough
                c = g[f"{how}{fold}"]
                if not (c == "pool100").any() or (how == "random" and (g.scen == "na").all()): continue
                m.load_state_dict(st); fit(m, list(g.text[c == "pool100"]), g.label.values[c == "pool100"], 5, 0); te = np.where(c == "test")[0]
                z = np.full(len(g), np.nan, np.float32); z[te] = score(m, list(g.text.iloc[te])); r[f"few100_{how}{fold}|{b}"] = z
    save(fname("source", cell, a), train_mcc=q, retries=t, **r)

def job_ceiling(b, how, seed):
    fit, score, train = FTT; g = TGT[MAIN, b]; po = (g[f"{how}{seed}"] != "test").values
    m, q, t = train(list(g.text[po]), g.label.values[po], int(seed)); z = np.full(len(g), np.nan, np.float32); z[~po] = score(m, list(g.text[~po]))
    save(fname("ceiling", b, how + seed), train_mcc=q, retries=t, score=z)

PROMPT = ("You are a message security filter. Decide whether the message below is phishing (including scams and spam) or legitimate. "
          "The message may be in any language. Links may have been removed or replaced by a placeholder, which is not evidence either way.\n\n"
          "Message:\n<<<\n{}\n>>>\n\nAnswer with one word: phishing or legitimate.")
def job_llm(chunk, texts):
    tok, m, P, L = LM; s = np.empty(len(texts), np.float32); x = []
    for t in texts:
        t = tok.decode(tok(t, add_special_tokens=False).input_ids[:512]); x.append(tok.apply_chat_template([{"role": "user", "content": PROMPT.format(t)}], tokenize=False, add_generation_prompt=True))
    def f(b):
        with torch.no_grad(): z = m(**tok([x[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device), logits_to_keep=1, use_cache=False).logits[:, -1].float()
        s[b] = torch.sigmoid(z[:, P].logsumexp(-1) - z[:, L].logsumexp(-1)).cpu().numpy()
    for b in batches(x, 16)[::-1]: halving(f, b)              # longest first, so a memory problem shows at once
    assert np.isfinite(s).all(); save(fname("llm", chunk), score=s, text=np.array(texts, dtype=str))

jobs = []
if "llm" in STAGES:
    u = sorted({t for g in TGT.values() for t in g.text}); u = u[:48] if SMOKE else u; jobs += [("llm", f"{i // 500:03d}", u[i:i + 500]) for i in range(0, len(u), 500)]
cells = [MAIN] + sorted({c for c, _ in SRC} - {MAIN})
if "source" in STAGES: jobs += [("source", c, a) for c in cells for cc, a in SRC if cc == c]
if "ceiling" in STAGES: jobs += [("ceiling", b, how, s) for how in ("scenario", "random") for b in sorted({d for c, d in TGT if c == MAIN}) for s in ("012" if how == "scenario" else "0") if how == "scenario" or not (TGT[MAIN, b].scen == "na").all()]
name = lambda j: fname("llm", j[1]) if j[0] == "llm" else fname("ceiling", j[1], j[2] + j[3]) if j[0] == "ceiling" else fname(*j)
if "ONLY" in E: jobs = [j for j in jobs if any(k in name(j) for k in E["ONLY"].split(","))]
total = len(jobs); jobs = [j for i, j in enumerate(jobs) if i % N == SH and name(j) not in done]; log(len(jobs), "jobs left for this GPU, of", total, "in total")
FTT = LM = None; kind = {}; failed = []
for i, j in enumerate(jobs):
    if (time.time() - T0) / 3600 > HOURS: log("time budget reached;", len(jobs) - i, "jobs left. Run again with this output attached."); break
    t = time.time()
    try:
        if j[0] == "llm":
            if LM is None:
                tok = AutoTokenizer.from_pretrained(LLM, padding_side="left"); kw = {}
                if AMP:
                    from transformers import BitsAndBytesConfig; kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16), device_map={"": 0})
                m = AutoModelForCausalLM.from_pretrained(LLM, **kw).eval(); f = lambda ws: sorted({tok(w, add_special_tokens=False).input_ids[0] for w in ws})
                P, L = f(["phishing", "Phishing"]), f(["legitimate", "Legitimate"]); assert not set(P) & set(L); LM = tok, m, P, L; t = time.time()
            job_llm(*j[1:])
        else:
            if LM is not None: LM = tok = m = None; gc.collect(); torch.cuda.empty_cache()
            FTT = FTT or ft_tools(); (job_source if j[0] == "source" else job_ceiling)(*j[1:])
    except Exception:
        failed.append(name(j)); log("FAILED", name(j)); traceback.print_exc(limit=-3)
        if len(failed) >= 5 and not kind: log("nothing works, stopping"); break
        gc.collect(); torch.cuda.empty_cache(); continue
    kind.setdefault((j[0], j[1] if j[0] == "source" else ""), []).append(time.time() - t); k = kind[(j[0], j[1] if j[0] == "source" else "")]
    log(f"{i + 1}/{len(jobs)}", name(j), f"{time.time() - t:.0f}s (average for this kind {np.mean(k):.0f}s)")
else: log("ALL JOBS DONE" if not failed else "finished with failures")
if failed: log(len(failed), "FAILED jobs:", *failed); sys.exit(1)
