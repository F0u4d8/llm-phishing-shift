"""Fine-tuned detector with 100 target labels and trained on the target (ceiling), corrected folds; next to the A/B/LLM numbers.
Run: python3 revision/strong_cv.py -> results/strong/strong_cv.csv, strong_cv_stats.csv   (random split: fold 0 only for LLM-written targets)"""
import glob, os
import numpy as np, pandas as pd
from analysis_a5_a10 import pair_matrix, boot_draws, cluster_mean, summarize, SEED, ROOT
import a6_a8 as low
R = ROOT / "results"; M = "v2_nolinks"
D = pd.read_csv(ROOT / "kaggle/domains_cv.csv.gz", keep_default_na=False, dtype=str); D["label"] = D.label.astype(int)
G = {b: g.reset_index(drop=True) for b, g in D[(D.side == "tgt") & (D.cell == M)].groupby("domain")}; rows = []; files = sorted(glob.glob(str(R / "strong/cv/**/*.npz"), recursive=True)); assert len(files) == 110
def rec(a, b, method, h, i, s):
    g = G[b]; t = (g[h + i] == "test").values; assert len(s) == len(g) and np.isfinite(s[t]).all()   # only test messages are scored
    rows.append(dict(src=a, tgt=b, rep="ft", method=method, split=h, seed=int(i), **low.low_prev(g.label.values[t], s[t])))
for p in files:
    f = np.load(p); k = os.path.basename(p)[:-4].replace("+", "|").split("__"); assert float(f["train_mcc"]) > .5, p
    for key in ([f"{k[2]}|{k[1]}"] if k[0] == "ceiling" else [x for x in f.files if "|" in x]):
        m, b = key.split("|", 1); s = f["score"] if k[0] == "ceiling" else f[key]; a = b if k[0] == "ceiling" else k[2]
        if m == "naive": [rec(a, b, "naive", h, i, s) for h in ("scenario", "random") for i in "012"]; continue
        how, i = m.split("_")[-1][:-1], m[-1]
        for h in (("scenario", "random") if (G[b].scen == "na").all() else (how,)): rec(a, b, "upper" if k[0] == "ceiling" else "fewshot_100", h, i, s)
d = pd.DataFrame(rows); d.to_csv(R / "strong/strong_cv.csv", index=False)
u = d[d.method == "upper"]; d = pd.concat([d[d.method != "upper"]] + [u.assign(src=a) for a in G]); d = d[d.src != d.tgt]          # ceiling: one value per target, repeated over sources as in scenario_cv.csv
ab = pd.read_csv(R / M / "scenario_cv.csv").query("src != 'multi'"); print(d.groupby(["method", "split"]).size(), ab[ab.method.isin(["naive", "fewshot_100", "upper"])].groupby(["rep", "method", "split"]).size())
st = pd.read_csv(R / "strong/strong_2x2.csv").query("cell == @M"); old = st[st.detector == "ft"]; L = st[st.detector == "llm"]
L = pd.concat([L.assign(src=a) for a in G]); L = L[L.src != L.tgt]
names = sorted(G); out = []; rng = np.random.RandomState(SEED); cs, ct = (boot_draws(len(names), rng) for _ in range(2))
def ci(what, x, y=None):
    m = pair_matrix(x, names); m = m if y is None else m - pair_matrix(y, names); p, lo, hi, pv = summarize(np.nanmean(m), cluster_mean(m, cs, ct))
    out.append(dict(what=what, n=int((~np.isnan(m)).sum()), mcc=p, lo=lo, hi=hi, p=pv, auc=x.auc.mean() if y is None else np.nan))
g = lambda x, k, h="scenario": x[(x.method == k) & (x.split == h)]; gen = lambda x: x[~x.tgt.str.startswith("human")]; hum = lambda x: x[x.tgt.str.startswith("human")]
A, B = (ab[ab.rep == r] for r in ("handcrafted", "embeddings")); K = ("naive", "fewshot_100", "upper"); l = L[L.split == "scenario"]
for k in K: ci(f"ft {k}", g(d, k))
ci("ft naive, first run", old[old.split == "scenario"]); ci("ft naive, this run - first run", g(d, "naive"), old[old.split == "scenario"]); ci("ft 100 labels - naive", g(d, K[1]), g(d, "naive"))
for k in K:
    ci(f"ft-A {k}", g(d, k), g(A, k)); ci(f"ft-B {k}", g(d, k), g(B, k)); ci(f"ft {k} - LLM", g(d, k), l)
    for n, x in (("ft", d), ("A", A), ("B", B)):
        r, s = (gen(g(x, k, h)) for h in ("random", "scenario")); r0 = r[r.seed == 0]
        ci(f"LLM targets: {n} {k} random fold 0", r0); ci(f"LLM targets: {n} {k} scenario", s); ci(f"LLM targets: {n} {k} scenario-random fold 0", s, r0)
    ci(f"human targets: ft {k}", hum(g(d, k)))
ci("B 100 labels - LLM", g(B, K[1]), l); ci("LLM targets: ft 100 - LLM", gen(g(d, K[1])), gen(l)); ci("LLM targets: LLM detector", gen(l))
o = pd.DataFrame(out).round(4); o.to_csv(R / "strong/strong_cv_stats.csv", index=False); pd.set_option("display.width", 200); print(o.round(3).to_string(index=False))
x = g(d, K[1]).copy(); print(gen(d[d.split == "scenario"]).assign(l=lambda q: q.tgt.str.split("|").str[1]).groupby(["l", "method"]).mcc.mean().unstack().round(3)); print(gen(d[d.split == "scenario"]).groupby(["method", "seed"]).mcc.mean().unstack().round(3))
z = d[d.split == "scenario"].groupby("method")[["mcc", "auc", "tpr_fpr1", "pr_auc_1pct", "tpr_at05", "fpr_at05"]].mean(); z["prec1"] = .01 * z.tpr_at05 / (.01 * z.tpr_at05 + .99 * z.fpr_at05); print(z.round(3))
