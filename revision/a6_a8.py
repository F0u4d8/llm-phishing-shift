"""Reviewer items A6 + A8 on the main (no-link) protocol. Same domains, seeds and 50/50 splits as rerun_v2 / rerun_v2_ext.

A6  Rep B (frozen multilingual MiniLM) with k labelled target messages (k = 10/50/100) and multi-source training;
    Rep A rerun alongside so both reps share the exact same splits and few-shot samples.
A8  Low-prevalence metrics on the held-out target half, for naive, few-shot, ceiling and multi-source, both reps:
      tpr_fpr1 / tpr_fpr01   TPR at FPR <= 1% / 0.1% (threshold chosen on the test scores: a ranking-quality bound)
      pr_auc                 average precision on the (balanced) test half
      pr_auc_1pct            average precision re-weighted to 1% phishing prevalence
      ppv1_at05              precision at 1% prevalence for the deployed 0.5 threshold, from its TPR and FPR
      n_neg                  legit messages in the test half (FPR resolution is 1/n_neg)

Run:  python3 revision/a6_a8.py            -> results/v2_nolinks/a6_a8.csv
      python3 revision/a6_a8.py --limit 4  (smoke test)
"""
import sys
if "--nolinks" not in sys.argv:
    sys.argv.append("--nolinks")
import time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score, roc_curve, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_v2 as v2, rerun_fixed as rf, rerun_v2_ext as ext

KS = (10, 50, 100)
PREV = 0.01


def tpr_at_fpr(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= f].max())


def low_prev(y, s, tau=0.5):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = y == 1, y == 0
    tpr, fpr = (s[pos] >= tau).mean(), (s[neg] >= tau).mean()
    w = np.where(pos, PREV / pos.mean(), (1 - PREV) / neg.mean())          # reweight test half to 1% prevalence
    den = tpr * PREV + fpr * (1 - PREV)
    return dict(mcc=matthews_corrcoef(y, (s >= tau).astype(int)), auc=roc_auc_score(y, s),
                pr_auc=average_precision_score(y, s), pr_auc_1pct=average_precision_score(y, s, sample_weight=w),
                tpr_fpr1=tpr_at_fpr(y, s, 0.01), tpr_fpr01=tpr_at_fpr(y, s, 0.001),
                tpr_at05=tpr, fpr_at05=fpr, ppv1_at05=(tpr * PREV / den) if den > 0 else np.nan, n_neg=int(neg.sum()))


def eval_pair(args):
    a, b, src, tgt = args
    L = rf._lib(); rows = []
    for rep in ("handcrafted", "embeddings"):
        for seed in rf.SEEDS:
            rng = np.random.RandomState(seed)                                 # identical split to rf.eval_pair
            idx = rng.permutation(len(tgt)); cut = len(tgt) // 2
            test, pool = tgt.iloc[idx[:cut]], tgt.iloc[idx[cut:]]
            if test.label.nunique() < 2 or pool.label.nunique() < 2:
                continue
            tf = L["make_transform"](list(src.text)) if rep == "handcrafted" else ext.emb_transform(list(src.text))
            Xs, ys = tf(list(src.text)), src.label.values
            Xt, yt = tf(list(test.text)), test.label.values
            fit = lambda X, y: L["make_model"]("logreg").fit(X, y)
            rec = lambda m, s: rows.append(dict(src=a, tgt=b, rep=rep, seed=seed, method=m, **low_prev(yt, s)))
            rec("naive", rf._scores(fit(Xs, ys), Xt))
            if a == "multi":
                rec("upper", rf._scores(fit(tf(list(pool.text)), pool.label.values), Xt))
                continue
            rec("upper", rf._scores(fit(tf(list(pool.text)), pool.label.values), Xt))
            for k in KS:
                if k >= len(pool):
                    continue
                sel = pool.groupby("label", group_keys=False).apply(                # same sample as rf.eval_pair
                    lambda g: g.sample(max(1, round(k * len(g) / len(pool))), random_state=seed))
                m = fit(np.vstack([Xs, tf(list(sel.text))]), np.concatenate([ys, sel.label.values]))
                rec(f"fewshot_{k}", rf._scores(m, Xt))
    return rows


def self_check():
    y = np.array([1] * 50 + [0] * 50); s = np.r_[np.linspace(0.6, 1, 50), np.linspace(0, 0.4, 50)]
    r = low_prev(y, s)
    assert r["mcc"] == 1 and r["tpr_fpr1"] == 1 and r["ppv1_at05"] == 1 and abs(r["pr_auc_1pct"] - 1) < 1e-9
    s2 = np.r_[np.full(50, 0.9), np.r_[np.full(10, 0.9), np.full(40, 0.1)]]          # 20% FPR at 0.5
    r2 = low_prev(y, s2)
    assert abs(r2["fpr_at05"] - 0.2) < 1e-9 and abs(r2["ppv1_at05"] - 0.01 / (0.01 + 0.2 * 0.99)) < 1e-9


if __name__ == "__main__":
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
    jobs += [("multi", b, pd.concat([v2.side(doms[a], "src").groupby("label", group_keys=False)
                                     .apply(lambda g: g.sample(min(len(g), 300), random_state=0))
                                     for a in names if a != b]), v2.side(doms[b], "tgt")) for b in names]
    if "--limit" in sys.argv:
        jobs = jobs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    t = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), initializer=ext._init, initargs=(emb,)) as ex:
        for i, r in enumerate(ex.map(eval_pair, jobs, chunksize=2)):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} jobs  {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df["regime"] = [rf.regime(a, b) for a, b in zip(df.src, df.tgt)]
    out = v2.OUT / ("a6_a8_smoke.csv" if "--limit" in sys.argv else "a6_a8.csv")
    df.to_csv(out, index=False)
    print("done", len(df), "rows", f"{time.time() - t:.0f}s ->", out)
