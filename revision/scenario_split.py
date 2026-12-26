"""Does sentence/template reuse inside a scenario inflate the ceiling and the few-shot scores?
LLM targets only (396 transfers, main no-link protocol). The random 50/50 pool/test split is compared with a
scenario-disjoint one (pool: 5 of the 9 target scenarios and topics; test: the other 4).
Run: python3 revision/scenario_split.py -> results/v2_nolinks/scenario_split.csv
     --clean  also removes what a deleted link leaves behind (a colon before it, final punctuation), in both classes,
              and adds the human targets (random split only) -> scenario_split_clean_<reps>.csv; combine with --humanlegit
     --repA / --repB   one representation only"""
import re, sys, os, time
if "--nolinks" not in sys.argv: sys.argv.append("--nolinks")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(k, "1")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_v2 as v2, rerun_fixed as rf, rerun_v2_ext as ext

CLEAN = "--clean" in sys.argv
if CLEAN:
    _U = re.compile(r" ?[:：]? ?(?:" + v2.URL_RE.pattern + ")", re.I)
    def _clean(t):
        t = re.sub(r"\s+", " ", _U.sub(" ", re.sub(r"\s+", " ", t))); n = len(t)
        while n and not t[n - 1].isalnum(): n -= 1                 # linear; a regex backtracks on long rules of dashes
        return t[:n].strip()
    v2.norm_urls = _clean
    assert v2.norm_urls("Verify now: hxxp://a[.]tld/x") == "Verify now" and v2.norm_urls("Paid: 20. See https://a[.]tld/x ok.") == "Paid: 20. See ok"
REPS = "A" if "--repA" in sys.argv else "B" if "--repB" in sys.argv else "AB"

def split(tgt, seed, how):
    rng = np.random.RandomState(seed)
    if how == "random":
        idx = rng.permutation(len(tgt)); cut = len(tgt) // 2
        return idx[:cut], idx[cut:]
    pool = [s for p in "sb" for s in rng.permutation(sorted(x for x in tgt.scen.unique() if x[0] == p))[:5]]
    m = tgt.scen.isin(pool).values
    assert not set(tgt.scen[m]) & set(tgt.scen[~m])
    return np.where(~m)[0], np.where(m)[0]

def run_source(args):
    a, src, tgts = args; L = rf._lib(); rows = []; ys = src.label.values
    fit = lambda X, y: L["make_model"]("logreg").fit(X, y)
    for rep in REPS:
        tf = (L["make_transform"] if rep == "A" else ext.emb_transform)(list(src.text))
        Xs = tf(list(src.text)); naive = fit(Xs, ys)
        for b, tgt in tgts:
            X, y = np.asarray(tf(list(tgt.text))), tgt.label.values
            for how in ("random", "scenario") if tgt.scen.str.match("[sb]").all() else ("random",):
                for seed in rf.SEEDS:
                    te, po = split(tgt, seed, how)
                    lab = tgt.iloc[po].reset_index(drop=True)
                    sel = np.concatenate([g.sample(min(len(g), max(1, round(100 * len(g) / len(lab)))), random_state=seed).index
                                          for _, g in lab.groupby("label")])
                    for m, clf in (("naive", naive), ("fewshot_100", fit(np.vstack([Xs, X[po][sel]]), np.r_[ys, y[po][sel]])),
                                   ("upper", fit(X[po], y[po]))):
                        mcc, auc = rf._metrics(y[te], rf._scores(clf, X[te]), 0.5)
                        rows.append(dict(src=a, tgt=b, rep=rep, split=how, seed=seed, method=m, mcc=mcc, auc=auc))
    return rows

if __name__ == "__main__":
    t = time.time(); doms = v2.build_domains(); texts = sorted({x for d in doms.values() for x in d.text})
    emb = {}
    if "B" in REPS:
        from sentence_transformers import SentenceTransformer
        vec = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2").encode(
            texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        emb = dict(zip(texts, np.asarray(vec, dtype=float)))
    print("embedded", round(time.time() - t), flush=True)
    jobs = [(a, v2.side(d, "src"), [(b, v2.side(e, "tgt")) for b, e in doms.items() if b != a and (CLEAN or not b.startswith("human"))])
            for a, d in doms.items()]
    with ProcessPoolExecutor(6, initializer=ext._init, initargs=(emb,)) as ex:
        rows = [r for rs in ex.map(run_source, jobs) for r in rs]
    df = pd.DataFrame(rows); df.to_csv(v2.OUT / (f"scenario_split_clean_{REPS}.csv" if CLEAN else "scenario_split.csv"), index=False)
    print(df.groupby(["rep", "method", "split"])[["mcc", "auc"]].mean().unstack().round(3)); print(len(df), round(time.time() - t), "s")
