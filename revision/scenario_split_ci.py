"""95% two-way cluster-bootstrap intervals for scenario_split.py outputs. Run: python3 revision/scenario_split_ci.py
-> results/v2_nolinks/analysis/scenario_split_ci.csv"""
import numpy as np, pandas as pd
from pathlib import Path
from analysis_a5_a10 import pair_matrix, boot_draws, cluster_mean, summarize, load, SEED, ROOT
D = ROOT / "results"; N = D / "v2_nolinks"; H = D / "v2_nolinks_humanlegit"; rows = []
def ci(name, d, e=None):
    names = sorted(set(d.src) | set(d.tgt)); rng = np.random.RandomState(SEED); cs, ct = (boot_draws(len(names), rng) for _ in range(2))
    M = pair_matrix(d, names); M = M if e is None else M - pair_matrix(e, names)
    p, lo, hi, pv = summarize(np.nanmean(M), cluster_mean(M, cs, ct))
    rows.append(dict(what=name, n=int((~np.isnan(M)).sum()), mcc=p, lo=lo, hi=hi, p=pv, auc=d.auc.mean()))
s = pd.read_csv(N / "scenario_split.csv")
for (r, m), g in s.groupby(["rep", "method"]):
    a, b = g[g.split == "scenario"], g[g.split == "random"]
    ci(f"LLM targets {r} {m} random", b); ci(f"LLM targets {r} {m} scenario-disjoint", a); ci(f"LLM targets {r} {m} diff", a, b)
for r in "AB":
    q = s[(s.rep == r) & (s.split == "scenario")]; ci(f"LLM targets {r} fewshot-naive scenario-disjoint", q[q.method == "fewshot_100"], q[q.method == "naive"])
c = pd.concat(pd.read_csv(N / f"scenario_split_clean_{r}.csv") for r in "AB"); c = c[c.split == "random"]
base, _ = load(N); base["rep"] = base.rep.map(dict(handcrafted="A", embeddings="B"))
for r in "AB":
    for m in ("naive", "upper"):
        g, b = c[(c.rep == r) & (c.method == m)], base[(base.rep == r) & (base.method == m)].drop_duplicates(["src", "tgt", "seed"])
        ci(f"clean 506 {r} {m}", g); ci(f"clean-base 506 {r} {m}", g, b)
ci("clean 506 B fewshot_100", c[(c.rep == "B") & (c.method == "fewshot_100")]); ci("clean 506 A fewshot_100", c[(c.rep == "A") & (c.method == "fewshot_100")])
h = pd.read_csv(H / "scenario_split_clean_A.csv"); common = set(h.src)
for m in ("naive", "upper"):
    ci(f"clean 20 human-legit A {m}", h[h.method == m]); g = c[(c.rep == "A") & (c.method == m) & c.src.isin(common) & c.tgt.isin(common)]; ci(f"clean 20 same-model A {m}", g)
o = pd.DataFrame(rows).round(3); o.to_csv(N / "analysis" / "scenario_split_ci.csv", index=False); print(len(common)); print(o.to_string(index=False))
