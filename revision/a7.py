"""A7 on the main (no-link) protocol: threshold controls and a small sensitivity sweep, both representations,
same domains / seeds / 50-50 splits as rerun_v2 + rerun_v2_ext.
  naive_median   naive classifier, label-free median-pool threshold (CORAL's rule)   -> separates rule from alignment
  coral_05       CORAL with the 0.5 threshold (naive's rule)
  pca_coral_20 / pca_coral_100      PCA dimension 20 / 100 (default 50)
  iw_clip5 / iw_clip100             IW weights clipped to [0.2, 5] / [0.01, 100] (default [0.1, 10]); ess = Kish ESS / n
  iw                                default IW, recorded with its ESS
  selftrain_080 / selftrain_095     self-training confidence 0.8 / 0.95 (default 0.9)
Run: HF_HUB_OFFLINE=1 python3 revision/a7.py [--limit 4]  -> results/v2_nolinks/a7.csv
"""
import sys
if "--nolinks" not in sys.argv:
    sys.argv.append("--nolinks")
import time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_v2 as v2, rerun_fixed as rf, rerun_v2_ext as ext


def iw(Xs, Xp, lo, hi):
    d = LogisticRegression(max_iter=1000, C=1.0).fit(np.vstack([Xs, Xp]), np.r_[np.zeros(len(Xs)), np.ones(len(Xp))])
    p = np.clip(d.predict_proba(Xs)[:, 1], 1e-6, 1 - 1e-6)
    w = np.clip(p / (1 - p) * len(Xs) / len(Xp), lo, hi)
    return w / w.mean()


def ess(w):
    return w.sum() ** 2 / (w ** 2).sum() / len(w)


def eval_pair(args):
    a, b, src, tgt = args
    L = rf._lib(); rows = []; sc = rf._scores
    for rep in ("handcrafted", "embeddings"):
        for seed in rf.SEEDS:
            rng = np.random.RandomState(seed)                        # identical split to rf.eval_pair
            idx = rng.permutation(len(tgt)); cut = len(tgt) // 2
            test, pool = tgt.iloc[idx[:cut]], tgt.iloc[idx[cut:]]
            if test.label.nunique() < 2 or pool.label.nunique() < 2:
                continue
            tf = L["make_transform"](list(src.text)) if rep == "handcrafted" else ext.emb_transform(list(src.text))
            Xs, ys = tf(list(src.text)), src.label.values
            Xp, Xt, yt = tf(list(pool.text)), tf(list(test.text)), test.label.values
            fit = lambda X, y, **k: L["make_model"]("logreg").fit(X, y, **k)
            med = lambda m, P: L["recalibrate_threshold"](sc(m, P))

            def rec(method, s, tau=0.5, **extra):
                mcc, auc = rf._metrics(yt, s, tau)
                rows.append(dict(src=a, tgt=b, rep=rep, seed=seed, method=method, mcc=mcc, auc=auc, **extra))

            m = fit(Xs, ys); rec("naive", sc(m, Xt)); rec("naive_median", sc(m, Xt), med(m, Xp))
            m = fit(L["coral"](Xs, Xp), ys); rec("coral", sc(m, Xt), med(m, Xp)); rec("coral_05", sc(m, Xt))
            for dim in (20, 100):
                pca = PCA(n_components=min(dim, Xs.shape[1], len(Xs) - 1), random_state=0).fit(Xs)
                Zp = pca.transform(Xp); m = fit(L["coral"](pca.transform(Xs), Zp), ys)
                rec(f"pca_coral_{dim}", sc(m, pca.transform(Xt)), med(m, Zp))
            for name, lo, hi in (("iw", 0.1, 10), ("iw_clip5", 0.2, 5), ("iw_clip100", 0.01, 100)):
                w = iw(Xs, Xp, lo, hi); rec(name, sc(fit(Xs, ys, sample_weight=w), Xt), ess=ess(w))
            for c in (0.8, 0.95):
                rec(f"selftrain_{int(c * 100):03d}", sc(L["self_train"]("logreg", Xs, ys, Xp, margin=c), Xt))
    return rows


def self_check():
    assert abs(ess(np.ones(10)) - 1) < 1e-12 and abs(ess(np.r_[np.ones(9) * 1e-9, 1.0]) - 0.1) < 1e-6
    w = iw(np.random.RandomState(0).randn(100, 3), np.random.RandomState(1).randn(80, 3) + 2, 0.2, 5)
    assert abs(w.mean() - 1) < 1e-9 and w.max() / w.min() <= 25 + 1e-9


if __name__ == "__main__":
    self_check(); v2.self_check()
    doms = v2.build_domains(); t = time.time(); emb = ext.embed(doms)
    print(f"embedded {len(emb)} texts in {time.time() - t:.0f}s", flush=True)
    names = sorted(doms)
    jobs = [(a, b, v2.side(doms[a], "src"), v2.side(doms[b], "tgt")) for a in names for b in names if a != b]
    if "--limit" in sys.argv:
        jobs = jobs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    t = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), initializer=ext._init, initargs=(emb,)) as ex:
        for i, r in enumerate(ex.map(eval_pair, jobs, chunksize=2)):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} pairs  {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows); df["regime"] = [rf.regime(a, b) for a, b in zip(df.src, df.tgt)]
    out = v2.OUT / ("a7_smoke.csv" if "--limit" in sys.argv else "a7.csv"); df.to_csv(out, index=False)
    print("done", len(df), "rows", f"{time.time() - t:.0f}s ->", out)
