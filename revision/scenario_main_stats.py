"""Tables for the scenario-disjoint main protocol. Run: python3 revision/scenario_main_stats.py -> results/scenario_cv_stats.csv"""
import numpy as np, pandas as pd
from analysis_a5_a10 import pair_matrix, boot_draws, cluster_mean, summarize, holm, load, endpoint, SEED, ROOT
R = ROOT / "results"; rows = []; rd = lambda c: pd.read_csv(R / c / "scenario_cv.csv")
def ci(table, name, d, e=None):
    names = sorted(set(d.src) | set(d.tgt)); rng = np.random.RandomState(SEED); cs, ct = (boot_draws(len(names), rng) for _ in range(2))
    M = pair_matrix(d, names); M = M if e is None else M - pair_matrix(e, names); p, lo, hi, pv = summarize(np.nanmean(M), cluster_mean(M, cs, ct))
    rows.append(dict(table=table, what=name, n=int((~np.isnan(M)).sum()), mcc=p, lo=lo, hi=hi, p=pv, auc=d.auc.mean() if e is None else np.nan))
def multi(table, name, d):
    v = d.groupby("tgt").mcc.mean().values; b = np.random.RandomState(SEED).choice(v, (10000, len(v))).mean(1)
    rows.append(dict(table=table, what=name, n=len(v), mcc=v.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), auc=d.auc.mean()))
m = rd("v2_nolinks"); s = m[(m.split == "scenario") & (m.src != "multi")]; mu = m[(m.split == "scenario") & (m.src == "multi")]
for r, L in (("handcrafted", "A"), ("embeddings", "B")):                          # random against scenario-disjoint folds, transfers into generated domains
    x = m[(m.rep == r) & (m.src != "multi") & ~m.tgt.str.startswith("human")]
    for k in ("naive", "fewshot_100", "upper"):
        u, v = (x[(x.method == k) & (x.split == h)] for h in ("random", "scenario")); ci("splits", f"{L} {k} random", u); ci("splits", f"{L} {k} scenario", v); ci("splits", f"{L} {k} scenario-random", v, u)
for r in ("handcrafted", "embeddings"):
    q = s[s.rep == r]; start = len(rows)
    for k in ("naive", "coral", "pca_coral", "iw", "selftrain", "fewshot_10", "fewshot_50", "fewshot_100", "upper"): ci("methods", f"{r} {k}", q[q.method == k])
    multi("methods", f"{r} multi-source", mu[(mu.rep == r) & (mu.method == "naive")])
for r in ("handcrafted", "embeddings"):
    q = s[s.rep == r]; [ci("diff", f"{r} {k}", q[q.method == k], q[q.method == "naive"]) for k in ("coral", "pca_coral", "iw", "selftrain", "fewshot_10", "fewshot_50", "fewshot_100")]
ci("diff", "B-A naive", s[(s.rep == "embeddings") & (s.method == "naive")], s[(s.rep == "handcrafted") & (s.method == "naive")])
common = sorted(set(rd("v2_humanlegit").src) - {"multi"})
for c in ("v2_humanlegit", "v2_nolinks_humanlegit", "v2", "v2_nolinks", "v2_nolinks_trunc", "v2_nolinks_lenmatch"):
    d = rd(c); d = d[(d.split == "scenario") & d.src.isin(common) & d.tgt.isin(common)]
    for r in ("handcrafted", "embeddings"):
        for k in ("naive", "upper"): ci("ladder", f"{c} {r} {k}", d[(d.rep == r) & (d.method == k)])
for c in ("v2_nolinks_trunc", "v2_nolinks_lenmatch", "v2_linkmatch", "v2"):
    d = rd(c); d = d[(d.split == "scenario") & (d.src != "multi")]
    for r in ("handcrafted", "embeddings"):
        q = d[d.rep == r]; [ci("variants", f"{c} {r} {k}", q[q.method == k]) for k in sorted(q.method.unique())]
        if "coral" in set(q.method): [ci("variants-diff", f"{c} {r} {k}", q[q.method == k], q[q.method == "naive"]) for k in ("coral", "selftrain")]
o = pd.DataFrame(rows); i = o.table == "diff"; o.loc[i, "p_holm"] = holm(o.loc[i, "p"]); o.round(4).to_csv(R / "scenario_cv_stats.csv", index=False)
pd.set_option("display.width", 200); print(o.round(3).to_string(index=False))
print(s.groupby(["regime", "rep", "method"]).mcc.mean().unstack([1, 2]).round(3).to_string())
s = s.assign(ep=[endpoint(a, b) for a, b in zip(s.src, s.tgt)]); print(s[s.method.isin(["naive", "upper"])].groupby(["ep", "rep", "method"]).mcc.mean().unstack([1, 2]).round(3))
s = s.assign(sl=s.src.str.split("|").str[1], tl=s.tgt.str.split("|").str[1]); print(s[s.method == "naive"].groupby(["rep", "sl", "tl"]).mcc.mean().unstack().round(3))
z = pd.concat([s, mu.assign(ep="", sl="", tl="")]).assign(k=lambda x: np.where(x.src == "multi", "multi", x.method)); z = z[~((z.src == "multi") & (z.method != "naive"))]; a = z.groupby(["rep", "k"])[["mcc", "auc", "tpr_fpr1", "pr_auc_1pct", "tpr_at05", "fpr_at05"]].mean(); a["prec1"] = .01 * a.tpr_at05 / (.01 * a.tpr_at05 + .99 * a.fpr_at05); print(a.round(3))
