"""Summaries for A4 / A7 / A9 with the same two-way cluster bootstrap as analysis_a5_a10 (Holm within each block).
Run after queue_a4_a7_a9.sh: python3 revision/summarize_a4_a7_a9.py > results/a4_a7_a9_summary.txt"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_a5_a10 as A

R = A.ROOT / "results"; pd.set_option("display.width", 200)


def boot_block(title, pairs, tests, names):
    """pairs: rows with src,tgt,rep,method,mcc. tests: [(label, rep, m1, m2)] -> diff m1 - m2."""
    rng = np.random.RandomState(A.SEED); cs, ct = A.boot_draws(len(names), rng), A.boot_draws(len(names), rng)
    M = lambda r, m: A.pair_matrix(pairs[(pairs.rep == r) & (pairs.method == m)], names)
    out = []
    for lab, r, m1, m2 in tests:
        D = M(r, m1) - (M(r, m2) if m2 else 0)
        pt, lo, hi, p = A.summarize(np.nanmean(D), A.cluster_mean(D, cs, ct)); out.append(dict(test=lab, est=pt, lo=lo, hi=hi, p=p))
    t = pd.DataFrame(out); t["p_holm"] = A.holm(t.p)
    print(f"\n== {title}\n" + t.round(4).to_string(index=False))


if __name__ == "__main__":
    nl = R / "v2_nolinks"
    # ---- A7 ----
    a7 = pd.read_csv(nl / "a7.csv"); names = sorted(set(a7.src) | set(a7.tgt))
    print("== A7 means\n" + a7.groupby(["rep", "method"])[["mcc", "auc"]].mean().round(3).unstack(0).to_string())
    e = a7[a7.ess.notna()].groupby(["rep", "method", "src", "tgt"]).ess.mean()
    print("\nIW effective sample size / n (per transfer):\n" + e.groupby(["rep", "method"]).describe()[["mean", "min", "25%", "50%"]].round(3).to_string())
    T = []
    for r in ("handcrafted", "embeddings"):
        T += [(f"{r}: naive_median - naive (threshold rule)", r, "naive_median", "naive"),
              (f"{r}: coral - naive_median (alignment, median rule)", r, "coral", "naive_median"),
              (f"{r}: coral_05 - naive (alignment, 0.5 rule)", r, "coral_05", "naive"),
              (f"{r}: pca_coral_20 - naive_median", r, "pca_coral_20", "naive_median"),
              (f"{r}: pca_coral_100 - naive_median", r, "pca_coral_100", "naive_median"),
              (f"{r}: iw_clip5 - naive", r, "iw_clip5", "naive"), (f"{r}: iw_clip100 - naive", r, "iw_clip100", "naive"),
              (f"{r}: selftrain_080 - naive", r, "selftrain_080", "naive"), (f"{r}: selftrain_095 - naive", r, "selftrain_095", "naive")]
    boot_block("A7 differences (Holm over this block)", a7, T, names)
    # median rule on imbalanced human targets
    hum = a7[a7.tgt.isin(["human|en|sms", "human|ar|sms"])]
    print("\nimbalanced targets (EN SMS 641/1500, AR SMS 181/224), mean MCC:\n" + hum.groupby(["rep", "tgt", "method"]).mcc.mean().unstack(0).loc[(slice(None), ["naive", "naive_median", "coral", "coral_05"]), :].round(3).to_string())

    # ---- A9 ----
    a68 = pd.read_csv(nl / "a6_a8.csv")
    single = a68[(a68.src != "multi") & (a68.method == "naive")].groupby(["rep", "tgt"]).mcc.mean().rename("avg_single")
    best = a68[(a68.src != "multi") & (a68.method == "naive")].groupby(["rep", "tgt", "src"]).mcc.mean().groupby(["rep", "tgt"]).max().rename("best_single")
    raw = pd.concat([pd.read_csv(nl / "a9.csv"), a68[a68.src == "multi"].assign(src="multi_full")])
    t = raw[raw.method == "naive"].groupby(["rep", "src", "tgt"]).mcc.mean().reset_index()
    t = t.merge(single.reset_index(), on=["rep", "tgt"]).merge(best.reset_index(), on=["rep", "tgt"])
    names = sorted(t.tgt.unique()); idx = {n: i for i, n in enumerate(names)}
    ct = A.boot_draws(len(names), np.random.RandomState(A.SEED))
    rows = []
    for (r, s), g in t.groupby(["rep", "src"]):
        v = np.full(len(names), np.nan); v[[idx[x] for x in g.tgt]] = g.mcc.values
        pt, lo, hi, _ = A.summarize(np.nanmean(v), (ct @ np.nan_to_num(v)) / (ct @ (~np.isnan(v)).astype(float)))
        rows.append(dict(rep=r, pool=s, mcc=pt, lo=lo, hi=hi, n_tgt=len(g), beats_avg_single=int((g.mcc > g.avg_single).sum()),
                         ge_best_single=int((g.mcc >= g.best_single).sum())))
    print("\n== A9 naive MCC by training pool (one-way bootstrap over targets)\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    lp = raw.groupby(["rep", "src", "method"])[["auc", "tpr_fpr1", "pr_auc_1pct", "tpr_at05", "fpr_at05"]].mean()
    lp["ppv1"] = lp.tpr_at05 * .01 / (lp.tpr_at05 * .01 + lp.fpr_at05 * .99)
    print("\nA9 low-prevalence view:\n" + lp.round(3).to_string())
    # LOGO restricted to LLM targets vs full pool on the same targets
    llm = t[~t.tgt.str.startswith("human")]
    print("\nLLM targets only:\n" + llm.groupby(["rep", "src"]).mcc.mean().unstack(0).round(3).to_string())

    # ---- A4 ----
    lm = R / "v2_linkmatch"
    print("\n== A4 domains (link rates after matching)\n" + pd.read_csv(lm / "domains.csv").to_string(index=False))
    for d in ("v2_humanlegit", "v2", "v2_linkmatch", "v2_nolinks"):
        f = R / d / "analysis" / "a5_means.csv"
        if f.exists():
            m = pd.read_csv(f); print(f"\n{d}:\n" + m[m.method.isin(["naive", "coral", "selftrain", "upper", "multi_naive", "fewshot_10", "fewshot_100", "pca_coral", "iw"])].round(3).to_string(index=False))
    for d in ("v2_linkmatch",):
        f = R / d / "analysis" / "a5_tests.csv"
        if f.exists():
            print(f"\n{d} tests:\n" + pd.read_csv(f).round(4).to_string(index=False))
    # links kept vs link-matched vs no links on identical domains
    rng = np.random.RandomState(A.SEED)
    rows = []
    frames = {d: pd.read_csv(R / d / "transfer_matrix_v2.csv") for d in ("v2", "v2_linkmatch", "v2_nolinks")}
    names = sorted(set(frames["v2"].src) - {"multi"}); cs, ct = A.boot_draws(len(names), rng), A.boot_draws(len(names), rng)
    for d, f in frames.items():
        for m in ("naive", "upper"):
            M = A.pair_matrix(f[(f.method == m) & (f.src != "multi")], names)
            pt, lo, hi, _ = A.summarize(np.nanmean(M), A.cluster_mean(M, cs, ct)); rows.append(dict(protocol=d, method=m, mcc=pt, lo=lo, hi=hi))
    print("\nA4 ladder, Rep A, 23 domains:\n" + pd.DataFrame(rows).round(3).to_string(index=False))
