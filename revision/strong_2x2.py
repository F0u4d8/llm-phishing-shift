"""Fine-tuned and LLM detectors in the four authorship x links cells, on the corrected folds (kaggle/domains_cv.csv.gz).
Run: python3 revision/strong_2x2.py -> results/strong/strong_2x2.csv   (few-shot and ceiling come from the kernel strong-phishing-cv)"""
import glob, os
import numpy as np, pandas as pd
from analysis_a5_a10 import pair_matrix, boot_draws, cluster_mean, summarize, SEED, ROOT
import a6_a8 as low
R = ROOT / "results"; C = ["v2_humanlegit", "v2_nolinks_humanlegit", "v2", "v2_nolinks"]
D = pd.read_csv(ROOT / "kaggle/domains_cv.csv.gz", keep_default_na=False, dtype=str); D["label"] = D.label.astype(int)
G = {k: g.reset_index(drop=True) for k, g in D[D.side == "tgt"].groupby(["cell", "domain"])}; O = {k: g.reset_index(drop=True) for k, g in pd.read_csv(ROOT / "kaggle/domains.csv.gz", keep_default_na=False, dtype=str).query("side == 'tgt'").groupby(["cell", "domain"])}
for k in G: assert (G[k].text.values == O[k].text.values).all()                         # same message order as the scores
rows = []; llm = {}; q = []
def rec(cell, a, b, det, s):
    g = G[cell, b]; assert len(s) == len(g) and np.isfinite(s).all()
    for h in ("scenario", "random"):
        for i in "012": t = (g[h + i] == "test").values; rows.append(dict(cell=cell, src=a, tgt=b, detector=det, split=h, seed=int(i), **low.low_prev(g.label.values[t], s[t])))
for p in sorted(glob.glob(str(R / "strong/merged/*.npz"))):
    f = np.load(p); k = os.path.basename(p)[:-4].replace("+", "|").split("__")
    if k[0] == "llm": llm.update(zip(f["text"].tolist(), f["score"].tolist())); continue
    q.append((k[1], k[2], int(f["retries"]), float(f["train_mcc"])))
    for key in f.files:
        if key.startswith("naive|"): rec(k[1], k[2], key.split("|", 1)[1], "ft", f[key])
for (c, b), g in G.items(): rec(c, "zero-shot", b, "llm", g.text.map(llm).values)
q = pd.DataFrame(q, columns=["cell", "src", "retries", "train_mcc"]); print(q.groupby("cell").agg(n=("src", "size"), retried=("retries", lambda x: (x > 0).sum()), collapsed=("train_mcc", lambda x: (x < .5).sum()), min_train_mcc=("train_mcc", "min")).round(3))
d = pd.DataFrame(rows); d.to_csv(R / "strong/strong_2x2.csv", index=False); com = sorted(d[(d.cell == C[0]) & (d.detector == "ft")].src.unique()); s = d[(d.split == "scenario") & d.tgt.isin(com)]
r = np.random.RandomState(SEED); cs, ct = (boot_draws(len(com), r) for _ in range(2)); mat = {c: pair_matrix(s[(s.detector == "ft") & (s.cell == c) & s.src.isin(com)], com) for c in C}
z = s[s.detector == "llm"].groupby(["cell", "tgt"]).mcc.mean().unstack(0); b = np.random.RandomState(SEED).choice(len(z), (10000, len(z)))
for a, c in [(x, None) for x in C] + [(C[0], C[3]), (C[2], C[3]), (C[0], C[1]), (C[0], C[2]), (C[1], C[3])]:
    X = mat[a] - (mat[c] if c else 0); v = (z[a] - (z[c] if c else 0)).values; w = v[b].mean(1)
    print(f"{a} {'- ' + c if c else ''}".ljust(48), "ft", [round(float(x), 3) for x in summarize(np.nanmean(X), cluster_mean(X, cs, ct))], " llm", round(v.mean(), 3), np.percentile(w, [2.5, 97.5]).round(3))
print(s[s.src.isin(com + ["zero-shot"])].groupby(["detector", "cell"]).auc.mean().unstack().round(3))
u = d[(d.cell == "v2_nolinks")]; u = u.assign(target=np.where(u.tgt.str.startswith("human"), "human", "LLM")); print(u.groupby(["detector", "split"]).mcc.mean().unstack().round(3)); print(u.groupby(["detector", "target", "split"])[["mcc", "auc"]].mean().unstack().round(3))
