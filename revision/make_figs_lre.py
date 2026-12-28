"""Figures of the LRE manuscript (corrected scenario folds, four detectors). Run: python3 revision/make_figs_lre.py -> lre_submission/figures/"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from analysis_a5_a10 import pair_matrix, boot_draws, cluster_mean, summarize, SEED, ROOT
R = ROOT / "results"; F = ROOT / "lre_submission/figures"; F.mkdir(parents=True, exist_ok=True); INK = "#333333"
DET = [("handcrafted", "A: n-grams", "#257de0", "o"), ("embeddings", "B: frozen encoder", "#f47230", "s"), ("ft", "C: fine-tuned", "#00a583", "^"), ("llm", "D: LLM, untrained", "#8a5bd1", "D")]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e3e3e3", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False})
def save(f, n): f.tight_layout(); f.savefig(F / n, dpi=300); plt.close(f)
def ci(d, names):
    r = np.random.RandomState(SEED); cs, ct = (boot_draws(len(names), r) for _ in range(2)); M = pair_matrix(d, names); return summarize(np.nanmean(M), cluster_mean(M, cs, ct))[:3]
def ci1(d):
    v = d.groupby("tgt").mcc.mean().values; b = np.random.RandomState(SEED).choice(v, (10000, len(v))).mean(1); return v.mean(), *np.percentile(b, [2.5, 97.5])
rd = lambda c: pd.read_csv(R / c / "scenario_cv.csv").query("split == 'scenario'"); st = pd.read_csv(R / "strong/strong_2x2.csv").query("split == 'scenario'")
C = [("v2_humanlegit", "Human legitimate,\nlinks kept"), ("v2_nolinks_humanlegit", "Human legitimate,\nlinks deleted"), ("v2", "Same model,\nlinks kept"), ("v2_nolinks", "Same model,\nlinks deleted (main)")]
com = sorted(set(rd(C[0][0]).src) - {"multi"})
fig, ax = plt.subplots(figsize=(7, 3)); out = []
for i, (r, n, c, m) in enumerate(DET):
    v = []
    for cell, _ in C:
        d = st[(st.detector == r) & (st.cell == cell)] if r in ("ft", "llm") else rd(cell).query("rep == @r and method == 'naive'"); d = d[d.tgt.isin(com)]
        v.append(ci1(d) if r == "llm" else ci(d[d.src.isin(com)], com))
    v = np.array(v); x = np.arange(4) + (i - 1.5) * .18; out.append((n, v.round(3).tolist())); ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=m, color=c, ms=6, lw=1.4, capsize=2, label=n)
    for a, b, h in zip(x, v[:, 0], v[:, 2]): ax.text(a, h + .02, f"{b:.2f}", ha="center", fontsize=6.5, color=INK)
ax.set_xticks(range(4), [l for _, l in C]); ax.set_ylabel("Mean MCC"); ax.set_ylim(0, 1.08); fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4); fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(F / "fig2_ladder.png", dpi=300); plt.close(fig)
for o in out: print(*o)
m = rd("v2_nolinks"); cv = pd.read_csv(R / "strong/strong_cv.csv").query("split == 'scenario'"); mean = lambda d: d.groupby(["src", "tgt"]).mcc.mean().mean()
fig, ax = plt.subplots(figsize=(5.4, 3.1))
for r, n, c, k in DET[:3]:
    ks = [0, 100] if r == "ft" else [0, 10, 50, 100]; d = cv if r == "ft" else m[(m.rep == r) & (m.src != "multi")]
    v = [mean(d[d.method == ("naive" if q == 0 else f"fewshot_{q}")]) for q in ks]; ax.plot(ks, v, color=c, lw=2, marker=k, ms=6, ls="--" if r == "ft" else "-"); ax.text(103, v[-1], f"{n} ({v[-1]:.2f})", va="center", fontsize=7, color=INK); print(n, np.round(v, 3))
l = st[(st.detector == "llm") & (st.cell == "v2_nolinks")].groupby("tgt").mcc.mean().mean(); ax.plot([0, 100], [l, l], color=DET[3][2], lw=2, ls=":"); ax.text(2, l + .02, f"D: LLM, no training ({l:.2f})", fontsize=7, color=INK)
ax.set_xlim(-3, 150); ax.set_xticks([0, 10, 50, 100]); ax.set_ylim(0, 1); ax.set_xlabel("Labelled target messages (k)"); ax.set_ylabel("Mean MCC, unseen scenarios"); save(fig, "fig3_label_efficiency.png")
fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
for ax, (r, n, _, _) in zip(axes, DET):
    d = (cv if r == "ft" else m[(m.rep == r) & (m.src != "multi")]).query("method == 'naive'"); h = d.assign(a=d.src.str.split("|").str[1].str.upper(), b=d.tgt.str.split("|").str[1].str.upper()).groupby(["a", "b"]).mcc.mean().unstack()
    ax.imshow(h, cmap="Blues", vmin=0, vmax=.7); ax.grid(False); ax.set_xticks(range(3), h.columns); ax.set_yticks(range(3), h.index); ax.set_title(n, fontsize=8, color=INK); ax.set_xlabel("target language")
    for i in range(3):
        for j in range(3): ax.text(j, i, f"{h.iloc[i, j]:.2f}", ha="center", va="center", color="white" if h.iloc[i, j] > .42 else INK)
axes[0].set_ylabel("source language"); save(fig, "fig5_lang_heatmap.png")
s = pd.read_csv(R / "scenario_cv_stats.csv").query("table == 'methods'").set_index("what"); K = ["naive", "coral", "pca_coral", "iw", "selftrain"]; fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
for ax, (r, n, c, _) in zip(axes, DET):
    p = s.loc[[f"{r} {k}" for k in K], ["mcc", "lo", "hi"]].values; ax.bar(range(5), p[:, 0], .6, color=["#8c8c8c"] + [c] * 4); ax.errorbar(range(5), p[:, 0], yerr=[p[:, 0] - p[:, 1], p[:, 2] - p[:, 0]], fmt="none", ecolor="#555555", lw=.9, capsize=2)
    for i, v in enumerate(p): ax.text(i, v[2] + .02, f"{v[0]:.2f}", ha="center", fontsize=7, color=INK)
    u = s.loc[f"{r} upper", "mcc"]; ax.axhline(u, color="#777777", ls="--", lw=1); ax.text(4.4, u + .02, f"ceiling {u:.2f}", ha="right", fontsize=7, color=INK); ax.axhline(0, color="#999999", lw=.6); ax.set_title(n, fontsize=8, color=INK)
    ax.set_xticks(range(5), ["Naive", "CORAL", "PCA +\nCORAL", "Importance\nweighting", "Self-\ntraining"], fontsize=7)
axes[0].set_ylabel("Mean MCC, unseen scenarios"); axes[0].set_ylim(-.05, 1); save(fig, "fig7_method_sweep.png")
