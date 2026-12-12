"""v3 figures (run AFTER make_figs_v2.py, which still draws fig1, fig4, fig5, fig6).
  fig2_ladder.png            shortcut ladder on the 20 common domains (A3), naive and ceiling, cluster-bootstrap 95% CIs
  fig3_label_efficiency.png  few-shot curves for both representations + multi-source (A6)
  fig7_method_sweep.png      label-free methods on both representations with cluster-bootstrap 95% CIs (A5)
Run: python3 revision/make_figs_v3.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_a5_a10 as A
import make_figs_v2 as V          # reuses its style; importing it redraws its figures, which is fine

R = A.ROOT / "results"; F = V.F; INK = V.INK
rng = np.random.RandomState(0)


def ci(M, cs, ct):
    pt, lo, hi, _ = A.summarize(np.nanmean(M), A.cluster_mean(M, cs, ct)); return pt, lo, hi


# ---- Fig 2: ladder (A3) ----
hl = pd.read_csv(R / "v2_humanlegit/transfer_matrix_v2.csv"); common = sorted((set(hl.src) | set(hl.tgt)) - {"multi"})
cs, ct = A.boot_draws(len(common), rng), A.boot_draws(len(common), rng)
rungs = [("Human legit\nlinks kept", "v2_humanlegit"), ("Human legit\nlinks removed", "v2_nolinks_humanlegit"),
         ("Same-model legit\nlinks kept", "v2"), ("Same-model legit\nlinks removed\n(main)", "v2_nolinks"),
         ("+ truncated", "v2_nolinks_trunc"), ("+ truncated,\nlength-matched", "v2_nolinks_lenmatch")]
vals = {}
for lab, f in rungs:
    d = pd.read_csv(R / f / "transfer_matrix_v2.csv").assign(rep="handcrafted")
    d = d[d.src.isin(common) & d.tgt.isin(common)]
    vals[lab] = {m: ci(A.pair_matrix(d[d.method == m], common), cs, ct) for m in ("naive", "upper")}
    print(lab.replace("\n", " "), {m: tuple(round(v, 3) for v in x) for m, x in vals[lab].items()})
fig, ax = plt.subplots(figsize=(7.2, 3.0)); x = np.arange(len(rungs))
for off, m, col, name in ((-0.2, "upper", "#9dc8f7", "Supervised ceiling"), (0.2, "naive", "#1757ac", "Naive transfer")):
    p = np.array([vals[l][m] for l, _ in rungs])
    ax.bar(x + off, p[:, 0], 0.36, color=col, label=name, edgecolor="white")
    ax.errorbar(x + off, p[:, 0], yerr=[p[:, 0] - p[:, 1], p[:, 2] - p[:, 0]], fmt="none", ecolor="#555555", lw=0.8, capsize=2)
    for xi, v in zip(x, p[:, 0]):
        ax.text(xi + off, v + 0.10 if m == "naive" else v + 0.11, f"{v:.2f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(x, [l for l, _ in rungs], fontsize=7); ax.set_ylabel("Mean MCC (Representation A)")
ax.set_ylim(0, 1.15); ax.legend(loc="upper right", ncol=2)
V.save(fig, "fig2_ladder.png")

# ---- Fig 3: label efficiency, both reps (A6) ----
a68 = pd.read_csv(R / "v2_nolinks/a6_a8.csv")
fig, ax = plt.subplots(figsize=(5.2, 3.0)); ks = [0, 10, 50, 100]
for rep, col, lab in (("handcrafted", "#9dc8f7", "A: hand-crafted + char n-grams"), ("embeddings", "#1757ac", "B: frozen MiniLM")):
    p = a68[(a68.rep == rep) & (a68.src != "multi")]
    v = [p[p.method == ("naive" if k == 0 else f"fewshot_{k}")].groupby(["src", "tgt"]).mcc.mean().mean() for k in ks]
    up = p[p.method == "upper"].groupby(["src", "tgt"]).mcc.mean().mean()
    mu = a68[(a68.rep == rep) & (a68.src == "multi") & (a68.method == "naive")].groupby("tgt").mcc.mean().mean()
    ax.plot(ks, v, color=col, lw=2, marker="o", ms=4, label=lab)
    for k, vv in zip(ks, v):
        ax.annotate(f"{vv:.2f}", (k, vv), textcoords="offset points", xytext=(3, -11 if rep == "handcrafted" else 6), fontsize=6.5, color=INK)
    ax.axhline(up, color=col, lw=0.8, ls="--"); ax.axhline(mu, color=col, lw=0.8, ls=":")
    print(rep, "fewshot", [round(a, 3) for a in v], "ceiling", round(up, 3), "multi", round(mu, 3))
ax.text(101, 0.985, "dashed: ceiling", ha="right", fontsize=6.5, color=INK, va="top")
ax.text(101, 0.925, "dotted: multi-source, no target labels", ha="right", fontsize=6.5, color=INK, va="top")
ax.set_xlabel("Labelled target messages added to the source (k)"); ax.set_ylabel("Mean MCC")
ax.set_xticks(ks); ax.set_ylim(0, 1.0); ax.legend(loc="lower right")
V.save(fig, "fig3_label_efficiency.png")

# ---- Fig 7: method sweep with CIs (A5) ----
main = pd.concat([pd.read_csv(R / "v2_nolinks/transfer_matrix_v2.csv").assign(rep="handcrafted"),
                  pd.read_csv(R / "v2_nolinks/transfer_matrix_ext.csv")])
main = main[main.src != "multi"]; names = sorted(set(main.src) | set(main.tgt))
cs, ct = A.boot_draws(len(names), rng), A.boot_draws(len(names), rng)
SW = ["naive", "coral", "pca_coral", "iw", "selftrain"]
fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
for ax, (rep, t) in zip(axes, (("handcrafted", "A: hand-crafted"), ("embeddings", "B: frozen embeddings"))):
    p = np.array([ci(A.pair_matrix(main[(main.rep == rep) & (main.method == m)], names), cs, ct) for m in SW])
    up = ci(A.pair_matrix(main[(main.rep == rep) & (main.method == "upper")], names), cs, ct)[0]
    ax.bar(range(len(SW)), p[:, 0], 0.7, color=[V.COL[m] for m in SW], edgecolor="white")
    ax.errorbar(range(len(SW)), p[:, 0], yerr=[p[:, 0] - p[:, 1], p[:, 2] - p[:, 0]], fmt="none", ecolor="#555555", lw=0.8, capsize=2)
    for i, vv in enumerate(p[:, 0]):
        ax.text(i, p[i, 2] + 0.02, f"{vv:.2f}", ha="center", fontsize=7, color=INK)
    ax.axhline(up, color="#999999", ls="--", lw=1); ax.text(len(SW) - 0.5, up - 0.06, f"ceiling {up:.2f}", ha="right", fontsize=7, color=INK)
    ax.set_xticks(range(len(SW)), ["Naive", "CORAL", "PCA$\\to$\nCORAL", "Imp.\nweight.", "Self-\ntrain."])
    ax.set_title(t, fontsize=8, color=INK); ax.axhline(0, color="#999999", lw=0.6)
    print(rep, "sweep", {m: tuple(round(v, 3) for v in r) for m, r in zip(SW, p)})
axes[0].set_ylabel("Mean MCC (95% cluster-bootstrap CI)"); axes[0].set_ylim(-0.05, 1.0)
V.save(fig, "fig7_method_sweep.png")
