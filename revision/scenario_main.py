"""MAIN protocol since 2026-12-26: scenario-disjoint target splits for every method (random split kept for comparison).
Three folds: the pool holds 6 of the 9 target scenarios and topics, the test set the other 3, and each is tested once.
Messages without a scenario (human corpora) are split at random. The column "seed" is the fold. All-human targets: same split in both.
Flags of rerun_v2 choose the cell. --full runs every method; otherwise only naive, multi-source naive and the ceiling.
  python3 revision/scenario_main.py --nolinks --full   -> results/v2_nolinks/scenario_cv.csv
  python3 revision/scenario_main.py <flags> --export F  writes the domains and splits for kaggle/ instead of running"""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(k, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
sys.path.insert(0, str(Path(__file__).resolve().parent))
_argv = list(sys.argv)
import rerun_v2 as v2, rerun_fixed as rf, rerun_v2_ext as ext, a6_a8 as low
sys.argv[:] = _argv                    # a6_a8 appends --nolinks on import; spawned workers would inherit it
FULL = "--full" in sys.argv; KS = (10, 50, 100)

def split(tgt, fold, how):
    """(test, pool) positions of fold 0, 1 or 2. Every scenario, topic and unlabelled message is tested exactly once over the folds.
    (Until 2026-12-27 three random 5/4 scenario draws were used; all three tested the same two hardest scenarios.)"""
    rng = np.random.RandomState(0); has = tgt.scen.str.match(r"^[sb]\d").values; f = np.empty(len(tgt), int)
    if how == "random" or not has.any():
        for y in (0, 1): i = np.where(tgt.label.values == y)[0]; f[rng.permutation(i)] = np.arange(len(i)) % 3
    else:
        for c in "sb": u = sorted(x for x in tgt.scen.unique() if x[0] == c); m = dict(zip(rng.permutation(u), np.arange(len(u)) % 3)); k = tgt.scen.isin(u).values; f[k] = tgt.scen[k].map(m)
        na = np.where(~has)[0]; f[rng.permutation(na)] = np.arange(len(na)) % 3
        assert not (set(tgt.scen[f == fold]) & set(tgt.scen[f != fold])) - {"na"}
    return np.where(f == fold)[0], np.where(f != fold)[0]

def fewshot(tgt, pool, k, seed):
    g = tgt.iloc[pool].assign(pos=pool)
    return np.concatenate([d.pos.sample(min(len(d), max(1, round(k * len(d) / len(g)))), random_state=seed).values for _, d in g.groupby("label")])

def run_source(args):
    a, src, tgts, rep = args; L = rf._lib(); rows = []; ys = src.label.values; sc = rf._scores
    fit = lambda X, y, **k: L["make_model"]("logreg").fit(X, y, **k)
    tf = (L["make_transform"] if rep == "handcrafted" else ext.emb_transform)(list(src.text))
    Xs = np.asarray(tf(list(src.text))); naive = fit(Xs, ys)
    if FULL and a != "multi": pca = PCA(n_components=min(50, Xs.shape[1], len(Xs) - 1), random_state=0).fit(Xs); Zs = pca.transform(Xs)
    for b, tgt in tgts:
        X, y = np.asarray(tf(list(tgt.text))), tgt.label.values; same = not tgt.scen.str.match(r"^[sb]\d").any()
        for how in ("scenario", "random"):
            for seed in rf.SEEDS:
                te, po = split(tgt, seed, how); Xp, Xt = X[po], X[te]
                if len(set(y[te])) < 2 or len(set(y[po])) < 2: continue
                def rec(m, s, tau=0.5):
                    r = low.low_prev(y[te], s, tau)
                    for h in (("scenario", "random") if same else (how,)): rows.append(dict(src=a, tgt=b, rep=rep, split=h, seed=seed, method=m, **r))
                rec("naive", sc(naive, Xt))
                if a == "multi": continue
                rec("upper", sc(fit(Xp, y[po]), Xt))
                if not FULL: continue
                for k in KS:
                    if k < len(po): i = fewshot(tgt, po, k, seed); rec(f"fewshot_{k}", sc(fit(np.vstack([Xs, X[i]]), np.r_[ys, y[i]]), Xt))
                if how == "random" and not same: continue            # label-free methods: random-split values already exist (transfer_matrix_*.csv)
                m = fit(L["coral"](Xs, Xp), ys); rec("coral", sc(m, Xt), L["recalibrate_threshold"](sc(m, Xp)))
                Zp = pca.transform(Xp); m = fit(L["coral"](Zs, Zp), ys); rec("pca_coral", sc(m, pca.transform(Xt)), L["recalibrate_threshold"](sc(m, Zp)))
                rec("iw", sc(fit(Xs, ys, sample_weight=ext.iw_weights(Xs, Xp)), Xt))
                rec("selftrain", sc(L["self_train"]("logreg", Xs, ys, Xp), Xt))
            if same: break
    return rows

if __name__ == "__main__":
    t = time.time(); doms = v2.build_domains(); names = sorted(doms); S, G = ({k: v2.side(d, r).reset_index(drop=True) for k, d in doms.items()} for r in ("src", "tgt"))
    if "--export" in sys.argv:
        out = []
        for k in names:
            e = G[k].assign(domain=k, side="tgt")
            for how in ("scenario", "random"):
                for seed in rf.SEEDS:
                    te, po = split(G[k], seed, how); r = np.full(len(e), "test", object); r[po] = "pool"
                    if len(po) > 100: r[fewshot(G[k], po, 100, seed)] = "pool100"
                    e[f"{how}{seed}"] = r
            out += [S[k].assign(domain=k, side="src"), e]
        pd.concat(out).assign(cell=v2.OUT.name).to_csv(sys.argv[sys.argv.index("--export") + 1], index=False); sys.exit()
    from sentence_transformers import SentenceTransformer
    texts = sorted({x for d in doms.values() for x in d.text})
    vec = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2").encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    emb = dict(zip(texts, np.asarray(vec, dtype=float))); print("embedded", round(time.time() - t), flush=True)
    jobs = [(a, S[a], [(b, G[b]) for b in names if b != a], r) for r in ("handcrafted", "embeddings") for a in names]
    jobs += [("multi", pd.concat([S[a].groupby("label", group_keys=False)[["text", "label", "scen"]].apply(lambda g: g.sample(min(len(g), 300), random_state=0))
                                  for a in names if a != b]), [(b, G[b])], r) for r in ("handcrafted", "embeddings") for b in names]
    if "--limit" in sys.argv: jobs = [(a, s, g[:2], r) for a, s, g, r in jobs[:1] + jobs[len(names):len(names) + 1] + jobs[-1:]]
    rows = []
    with ProcessPoolExecutor(5, initializer=ext._init, initargs=(emb,)) as ex:
        for i, r in enumerate(ex.map(run_source, jobs)): rows += r; print(f"{i + 1}/{len(jobs)} {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows); df["regime"] = [rf.regime(a, b) for a, b in zip(df.src, df.tgt)]
    if "--limit" not in sys.argv: df.to_csv(v2.OUT / "scenario_cv.csv", index=False)
    print(df.groupby(["rep", "method", "split"]).mcc.mean().unstack().round(3)); print("done", len(df), round(time.time() - t))
