"""Figures + numbers for the JISA v2 manuscript.
Main protocol = links stripped (results/v2_nolinks); with-links run (results/v2) is the comparison.
Writes PNGs to jisa_submission/figures/ and prints every number quoted in main.tex.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
F = ROOT / "jisa_submission" / "figures"; F.mkdir(parents=True, exist_ok=True)
ORDER = ["generator", "language", "modality", "generator+language", "generator+modality",
         "language+modality", "generator+language+modality"]
LAB = ["G", "L", "M", "G+L", "G+M", "L+M", "G+L+M"]
# fixed method -> colour (validated categorical slots 1-6, light mode); never re-ordered between figures
COL = {"naive": "#257de0", "coral": "#f47230", "selftrain": "#00b894", "upper": "#f2a600",
       "pca_coral": "#ee7fac", "iw": "#008a17"}
NAME = {"naive": "Naive", "coral": "CORAL", "selftrain": "Self-training", "upper": "Supervised ceiling",
        "pca_coral": "PCA$\\to$CORAL", "iw": "Importance weighting"}
INK, GRID = "#333333", "#e3e3e3"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False})


def pairs(f, extra=()):
    d = pd.read_csv(f)
    return d.groupby(["src", "tgt", "regime", *extra, "method"])[["mcc", "auc"]].mean().reset_index()


def wide(p, val="mcc", extra=()):
    w = p[p.regime != "multi-source"].pivot_table(index=["src", "tgt", "regime", *extra], columns="method", values=val)
    return w.reset_index()


def bars(ax, groups, series, values, width=0.8, fmt=None):
    n = len(series); w = width / n; x = np.arange(len(groups))
    for i, s in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * w, values[s], w * 0.92, color=COL.get(s, s), label=NAME.get(s, s),
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, groups); ax.axhline(0, color="#999999", lw=0.6)
    return x, w


def save(fig, name):
    fig.tight_layout(); fig.savefig(F / name, dpi=300); plt.close(fig); print("wrote", name)


N = pairs(ROOT / "results/v2_nolinks/transfer_matrix_v2.csv")
L = pairs(ROOT / "results/v2/transfer_matrix_v2.csv")
O = pairs(ROOT / "results/revision/transfer_matrix_fixed.csv")
wN, wL, wO = wide(N), wide(L), wide(O)
aN = wide(N, "auc")
M = ["naive", "coral", "selftrain", "upper"]

# ---------------- numbers for the text ----------------
print("pairs", len(wN))
tab = wN.groupby("regime")[M + ["fewshot_10", "fewshot_50", "fewshot_100"]].mean().reindex(ORDER)
tab.loc["overall"] = wN[M + ["fewshot_10", "fewshot_50", "fewshot_100"]].mean()
print("TABLE (no links)\n", tab.round(3).to_string())
print("AUC overall", aN[M].mean().round(3).to_dict())
for m in ["coral", "selftrain", "fewshot_10", "fewshot_100"]:
    d = (wN[m] - wN.naive).dropna()
    print(f"{m}-naive median {d.median():+.3f} p={wilcoxon(d).pvalue:.1e} win={(d > 0).mean():.2f}")
for r in ORDER:
    d = (wN.coral - wN.naive)[wN.regime == r]
    print(f"  coral-naive {r}: mean {d.mean():+.3f} median {d.median():+.3f} p={wilcoxon(d).pvalue:.2g} n={len(d)}")
print("links vs no links (overall)", {m: (round(wL[m].mean(), 3), round(wN[m].mean(), 3)) for m in M})
print("old protocol (human legit)", {m: round(wO[m].mean(), 3) for m in M})
mN = N[N.regime == "multi-source"].pivot_table(index="tgt", columns="method", values="mcc")
mL = L[L.regime == "multi-source"].pivot_table(index="tgt", columns="method", values="mcc")
print("multi-source naive", round(mN.naive.mean(), 3), "| with links", round(mL.naive.mean(), 3),
      "| beats mean single on", int((mN.naive > wN.groupby("tgt").naive.mean().reindex(mN.index)).sum()), "of", len(mN))
for w in (wN,):
    w["k"] = np.where(w.src.str.startswith("human"), "H", "G") + "$\\to$" + np.where(w.tgt.str.startswith("human"), "H", "G")
    print("endpoints\n", w.groupby("k")[M].mean().round(3).to_string(), w.k.value_counts().to_dict())
gg = wN[~wN.src.str.startswith("human") & ~wN.tgt.str.startswith("human")]
same = gg.src.str.split("|").str[0] == gg.tgt.str.split("|").str[0]
print("G->G same generator naive", round(gg[same].naive.mean(), 3), "cross", round(gg[~same].naive.mean(), 3))
up_link = wL.groupby("tgt").upper.mean(); up_no = wN.groupby("tgt").upper.mean()
print("ceiling drop when links removed (largest)", (up_link - up_no).sort_values(ascending=False).head(4).round(3).to_dict())

# Fig 1: regime x method (no links)
g = wN.groupby("regime")[M].mean().reindex(ORDER)
fig, ax = plt.subplots(figsize=(7, 3))
bars(ax, LAB, M, {m: g[m].values for m in M})
ax.set_ylabel("Mean MCC"); ax.set_xlabel("Shifted axes (G = generator, L = language, M = modality)")
ax.set_ylim(-0.1, 1.0); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
save(fig, "fig1_regime.png")

# Fig 2: the link shortcut — with vs without links, per method + multi-source
fig, ax = plt.subplots(figsize=(6, 2.8))
cats = M + ["multi"]
withv = [wL[m].mean() for m in M] + [mL.naive.mean()]
nov = [wN[m].mean() for m in M] + [mN.naive.mean()]
x = np.arange(len(cats))
ax.bar(x - 0.2, withv, 0.36, color="#9dc8f7", label="Links kept (normalized)", edgecolor="white")
ax.bar(x + 0.2, nov, 0.36, color="#1757ac", label="Links removed (main protocol)", edgecolor="white")
for xi, a, b in zip(x, withv, nov):
    ax.text(xi - 0.2, a + 0.02, f"{a:.2f}", ha="center", fontsize=7, color=INK)
    ax.text(xi + 0.2, b + 0.02, f"{b:.2f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(x, ["Naive", "CORAL", "Self-training", "Supervised\nceiling", "Multi-source\nnaive"])
ax.set_ylabel("Mean MCC"); ax.set_ylim(0, 1.05); ax.legend(loc="upper left")
save(fig, "fig2_links.png")

# Fig 3: label efficiency (one series: no legend, direct annotations)
ks = [0, 10, 50, 100]
vals = [wN.naive.mean()] + [wN[f"fewshot_{k}"].mean() for k in ks[1:]]
fig, ax = plt.subplots(figsize=(4.6, 2.8))
ax.plot(ks, vals, color=COL["naive"], lw=2, marker="o", ms=5)
for k, v in zip(ks, vals):
    ax.annotate(f"{v:.2f}", (k, v), textcoords="offset points", xytext=(4, 7), fontsize=7, color=INK)
ax.axhline(wN.upper.mean(), color="#999999", lw=1, ls="--")
ax.text(100, wN.upper.mean() + 0.02, f"supervised ceiling {wN.upper.mean():.2f}", ha="right", fontsize=7, color=INK)
ax.axhline(mN.naive.mean(), color="#999999", lw=1, ls=":")
ax.text(100, mN.naive.mean() - 0.06, f"multi-source, no target labels {mN.naive.mean():.2f}", ha="right", fontsize=7, color=INK)
ax.set_xlabel("Labelled target messages added to the source (k)"); ax.set_ylabel("Mean MCC")
ax.set_xticks(ks); ax.set_ylim(0, 1.0)
save(fig, "fig3_label_efficiency.png")

# Fig 4: human vs generated endpoints
kk = ["G$\\to$G", "G$\\to$H", "H$\\to$G", "H$\\to$H"]
e = wN.groupby("k")[M].mean().reindex(kk)
fig, ax = plt.subplots(figsize=(5, 2.8))
x4, w4 = bars(ax, ["LLM$\\to$LLM", "LLM$\\to$human", "human$\\to$LLM", "human$\\to$human"], ["naive", "coral", "upper"],
              {m: e[m].values for m in ["naive", "coral", "upper"]})
for i, m in enumerate(["naive", "coral", "upper"]):
    for xi, v in zip(x4, e[m].values):
        ax.text(xi + (i - 1) * w4, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=INK)
ax.set_ylabel("Mean MCC"); ax.set_ylim(0, 1.0); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save(fig, "fig4_endpoints.png")

# Fig 5: language heatmap (sequential blue), naive, no links
wN["sl"] = wN.src.str.split("|").str[1]; wN["tl"] = wN.tgt.str.split("|").str[1]
hm = wN.pivot_table(index="sl", columns="tl", values="naive").reindex(index=["en", "fr", "ar"], columns=["en", "fr", "ar"])
print("language matrix\n", hm.round(3).to_string())
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(3.8, 3.0))
im = ax.imshow(hm.values, cmap=cmap, vmin=0, vmax=0.25); ax.grid(False)
for i in range(3):
    for j in range(3):
        v = hm.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                                     color="white" if v > 0.13 else INK)
ax.set_xticks(range(3), ["EN", "FR", "AR"]); ax.set_yticks(range(3), ["EN", "FR", "AR"])
ax.set_xlabel("Target language"); ax.set_ylabel("Source language")
fig.colorbar(im, ax=ax, fraction=0.046, label="Mean naive MCC")
save(fig, "fig5_lang_heatmap.png")

# Fig 6/7: representation + extended sweep (needs rerun_v2_ext.py output)
ext = ROOT / "results/v2_nolinks/transfer_matrix_ext.csv"
if ext.exists():
    X = pairs(ext, extra=("rep",))
    xa = X[X.rep == "handcrafted"].pivot_table(index=["src", "tgt", "regime"], columns="method", values="mcc").reset_index()
    hand = wN.merge(xa[["src", "tgt", "pca_coral", "iw"]], on=["src", "tgt"])
    emb = X[X.rep == "embeddings"].pivot_table(index=["src", "tgt", "regime"], columns="method", values="mcc").reset_index()
    eauc = X[X.rep == "embeddings"].pivot_table(index=["src", "tgt"], columns="method", values="auc")
    SW = ["naive", "coral", "pca_coral", "iw", "selftrain", "upper"]
    print("SWEEP hand", hand[SW].mean().round(3).to_dict())
    print("SWEEP emb ", emb[SW].mean().round(3).to_dict(), "| emb AUC", eauc[["naive", "coral", "upper"]].mean().round(3).to_dict())
    print("emb by regime\n", emb.groupby("regime")[SW].mean().reindex(ORDER).round(3).to_string())
    for rep, w in (("hand", hand), ("emb", emb)):
        for m in ["coral", "pca_coral", "iw", "selftrain"]:
            d = (w[m] - w.naive).dropna(); print(f"  {rep} {m}-naive median {d.median():+.3f} p={wilcoxon(d).pvalue:.1e}")
    j = wN[["src", "tgt", "naive", "upper"]].merge(emb[["src", "tgt", "naive", "upper"]], on=["src", "tgt"], suffixes=("_a", "_b"))
    d = j.naive_b - j.naive_a; print(f"emb-hand naive median {d.median():+.3f} p={wilcoxon(d).pvalue:.1e} win={(d > 0).mean():.2f}")
    emb["k"] = np.where(emb.src.str.startswith("human"), "H", "G") + "$\\to$" + np.where(emb.tgt.str.startswith("human"), "H", "G")
    print("emb endpoints\n", emb.groupby("k")[["naive", "coral", "upper"]].mean().round(3).to_string())
    emb["sl"] = emb.src.str.split("|").str[1]; emb["tl"] = emb.tgt.str.split("|").str[1]
    print("emb language\n", emb.pivot_table(index="sl", columns="tl", values="naive").round(3).to_string())

    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    x = np.arange(len(M))
    a_, b_ = [hand[m].mean() for m in M], [emb[m].mean() for m in M]
    ax.bar(x - 0.2, a_, 0.36, color="#9dc8f7", label="A: hand-crafted + char n-grams", edgecolor="white")
    ax.bar(x + 0.2, b_, 0.36, color="#1757ac", label="B: frozen multilingual MiniLM", edgecolor="white")
    for xi, a, b in zip(x, a_, b_):
        ax.text(xi - 0.2, a + 0.02, f"{a:.2f}", ha="center", fontsize=7, color=INK)
        ax.text(xi + 0.2, b + 0.02, f"{b:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [NAME[m] for m in M]); ax.set_ylabel("Mean MCC"); ax.set_ylim(0, 1.05); ax.legend(loc="upper left")
    save(fig, "fig6_representation.png")

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, (t, w) in zip(axes, (("A: hand-crafted", hand), ("B: frozen embeddings", emb))):
        sw = SW[:-1]; v = [w[m].mean() for m in sw]
        ax.bar(range(len(sw)), v, 0.7, color=[COL[m] for m in sw], edgecolor="white")
        for i, vv in enumerate(v):
            ax.text(i, vv + 0.015, f"{vv:.2f}", ha="center", fontsize=7, color=INK)
        ax.axhline(w.upper.mean(), color="#999999", ls="--", lw=1)
        ax.text(len(sw) - 0.5, w.upper.mean() - 0.06, f"ceiling {w.upper.mean():.2f}", ha="right", fontsize=7, color=INK)
        ax.set_xticks(range(len(sw)), ["Naive", "CORAL", "PCA$\\to$\nCORAL", "Imp.\nweight.", "Self-\ntrain."])
        ax.set_title(t, fontsize=8, color=INK); ax.axhline(0, color="#999999", lw=0.6)
    axes[0].set_ylabel("Mean MCC"); axes[0].set_ylim(-0.05, 1.0)
    save(fig, "fig7_method_sweep.png")
else:
    print("(no ext results yet: fig6/fig7 skipped)")
