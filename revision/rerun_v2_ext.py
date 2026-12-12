"""JISA v2 journal-only extensions, on exactly the same domains / seeds / 50-50 splits as rerun_v2.py.

  Rep A (hand-crafted, rf.eval_pair already gave naive/coral/selftrain/upper/few-shot):
      + pca_coral  (PCA to 50 dims fit on source, then CORAL + label-free threshold, as CORAL)
      + iw         (importance weighting: source-vs-target-pool logistic domain classifier, w = p/(1-p))
  Rep B (frozen paraphrase-multilingual-MiniLM-L12-v2, standardized on source):
      naive, coral, selftrain, upper, pca_coral, iw

Run (main protocol = links stripped):
    python3 revision/rerun_v2_ext.py --nolinks          -> results/v2_nolinks/transfer_matrix_ext.csv
    python3 revision/rerun_v2_ext.py --nolinks --limit 4   (smoke test on 4 pairs)
"""
import sys, time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_v2 as v2, rerun_fixed as rf

PCA_DIM = 50
EMB = None   # text -> embedding, set per worker


def _init(emb):
    global EMB
    EMB = emb


def embed(doms):
    """text -> L2-normalized MiniLM embedding for every text in the domains (offline: model must be cached)."""
    from sentence_transformers import SentenceTransformer
    texts = sorted({t for d in doms.values() for t in d.text})
    vecs = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu").encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return dict(zip(texts, np.asarray(vecs, dtype=float)))


def emb_transform(src_texts):
    sc = StandardScaler().fit(np.vstack([EMB[t] for t in src_texts]))
    return lambda texts: sc.transform(np.vstack([EMB[t] for t in texts]))


def iw_weights(Xs, Xp):
    d = LogisticRegression(max_iter=1000, C=1.0).fit(np.vstack([Xs, Xp]), np.r_[np.zeros(len(Xs)), np.ones(len(Xp))])
    p = np.clip(d.predict_proba(Xs)[:, 1], 1e-6, 1 - 1e-6)
    w = np.clip(p / (1 - p) * len(Xs) / len(Xp), 0.1, 10.0)   # ponytail: fixed clip; tune only if weights blow up
    return w / w.mean()


def eval_pair_ext(args):
    a, b, src, tgt = args
    L = rf._lib()
    rows = []
    for rep in ("handcrafted", "embeddings"):
        for seed in rf.SEEDS:
            rng = np.random.RandomState(seed)                     # identical split to rf.eval_pair
            idx = rng.permutation(len(tgt)); cut = len(tgt) // 2
            test, pool = tgt.iloc[idx[:cut]], tgt.iloc[idx[cut:]]
            if test.label.nunique() < 2 or pool.label.nunique() < 2:
                continue
            tf = L["make_transform"](list(src.text)) if rep == "handcrafted" else emb_transform(list(src.text))
            Xs, ys = tf(list(src.text)), src.label.values
            Xp, Xt, yt = tf(list(pool.text)), tf(list(test.text)), test.label.values

            def rec(method, s, t0, tau=0.5):
                mcc, auc = rf._metrics(yt, s, tau)
                rows.append(dict(src=a, tgt=b, rep=rep, seed=seed, method=method, mcc=mcc, auc=auc, secs=time.time() - t0))

            sc = rf._scores
            if rep == "embeddings":
                t0 = time.time(); m = L["make_model"]("logreg").fit(Xs, ys); rec("naive", sc(m, Xt), t0)
                t0 = time.time(); Xa = L["coral"](Xs, Xp); m = L["make_model"]("logreg").fit(Xa, ys)
                rec("coral", sc(m, Xt), t0, L["recalibrate_threshold"](sc(m, Xp)))
                t0 = time.time(); m = L["self_train"]("logreg", Xs, ys, Xp); rec("selftrain", sc(m, Xt), t0)
                t0 = time.time(); m = L["make_model"]("logreg").fit(Xp, pool.label.values); rec("upper", sc(m, Xt), t0)
            t0 = time.time()
            pca = PCA(n_components=min(PCA_DIM, Xs.shape[1], len(Xs) - 1), random_state=0).fit(Xs)
            Zs, Zp, Zt = pca.transform(Xs), pca.transform(Xp), pca.transform(Xt)
            m = L["make_model"]("logreg").fit(L["coral"](Zs, Zp), ys)
            rec("pca_coral", sc(m, Zt), t0, L["recalibrate_threshold"](sc(m, Zp)))
            t0 = time.time()
            m = L["make_model"]("logreg").fit(Xs, ys, sample_weight=iw_weights(Xs, Xp)); rec("iw", sc(m, Xt), t0)
    return rows


def self_check():
    rng = np.random.RandomState(0)
    Xs, Xp = rng.randn(200, 5), rng.randn(150, 5) + 1.0
    w = iw_weights(Xs, Xp)
    assert abs(w.mean() - 1) < 1e-9 and w.min() > 0
    assert np.corrcoef(w, Xs.sum(1))[0, 1] > 0.3     # source points that look like the shifted target get more weight


if __name__ == "__main__":
    assert v2.NOLINKS or v2.LINKMATCH, "ext runs the main protocol (--nolinks) or the A4 protocol (--linkmatch)"
    self_check(); v2.self_check()
    doms = v2.build_domains()
    texts = sorted({t for d in doms.values() for t in d.text})
    t = time.time()
    from sentence_transformers import SentenceTransformer
    vecs = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu").encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    emb = dict(zip(texts, np.asarray(vecs, dtype=float)))
    print(f"embedded {len(texts)} texts in {time.time() - t:.0f}s", flush=True)
    names = sorted(doms)
    jobs = [(a, b, v2.side(doms[a], "src"), v2.side(doms[b], "tgt")) for a in names for b in names if a != b]
    if "--limit" in sys.argv:
        jobs = jobs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    t = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=(emb,)) as ex:
        for i, r in enumerate(ex.map(eval_pair_ext, jobs, chunksize=2)):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} pairs  {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df["regime"] = [rf.regime(a, b) for a, b in zip(df.src, df.tgt)]
    out = v2.OUT / ("transfer_matrix_ext_smoke.csv" if "--limit" in sys.argv else "transfer_matrix_ext.csv")
    df.to_csv(out, index=False)
    print("done", len(df), "rows", f"{time.time() - t:.0f}s ->", out)
