"""Extra numbers for the v3 manuscript: regime-level cluster-bootstrap CIs, ladder cells on the 20 common domains,
multi-source vs best single source. Run: python3 revision/numbers_v3.py > results/numbers_v3.txt"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_a5_a10 as A
R = A.ROOT / "results"
rng = np.random.RandomState(0)

def mats(d, rep, meth, names, keep=None):
    x = d[(d.rep == rep) & (d.method == meth)]
    if keep is not None: x = x[keep(x)]
    return A.pair_matrix(x, names)

main = pd.concat([pd.read_csv(R/"v2_nolinks/transfer_matrix_v2.csv").assign(rep="handcrafted"), pd.read_csv(R/"v2_nolinks/transfer_matrix_ext.csv")])
main = main[main.src != "multi"]
names = sorted(set(main.src) | set(main.tgt)); n = len(names)
cs, ct = A.boot_draws(n, rng), A.boot_draws(n, rng)
print("== regime-level method - naive, main protocol (cluster bootstrap; Holm within each rep x method family)")
for rep in ("handcrafted", "embeddings"):
    for meth in ("coral", "selftrain"):
        out = []
        for reg in sorted(main.regime.unique()):
            k = lambda x, reg=reg: x.regime == reg
            D = mats(main, rep, meth, names, k) - mats(main, rep, "naive", names, k)
            pt, lo, hi, p = A.summarize(np.nanmean(D), A.cluster_mean(D, cs, ct)); out.append([reg, pt, lo, hi, p])
        o = pd.DataFrame(out, columns=["regime", "diff", "lo", "hi", "p"]); o["p_holm"] = A.holm(o.p)
        print(rep, meth); print(o.round(4).to_string(index=False))
for rep in ("handcrafted", "embeddings"):
    M = mats(main, rep, "naive", names); pt, lo, hi, _ = A.summarize(np.nanmean(M), A.cluster_mean(M, cs, ct))
    a = main[(main.rep == rep) & (main.method == "naive")].groupby(["src", "tgt"]).auc.mean()
    print(f"{rep} naive MCC {pt:.3f} [{lo:.3f},{hi:.3f}]  AUC {a.mean():.3f}")

print("\n== ladder on 20 common domains (Rep A naive / ceiling), cluster-bootstrap CI")
hl = pd.read_csv(R/"v2_humanlegit/transfer_matrix_v2.csv"); common = sorted((set(hl.src) | set(hl.tgt)) - {"multi"})
c2, t2 = A.boot_draws(len(common), rng), A.boot_draws(len(common), rng)
for lab, f in [("human legit, links kept", "v2_humanlegit"), ("human legit, links removed", "v2_nolinks_humanlegit"),
               ("same-gen, links kept", "v2"), ("same-gen, links removed", "v2_nolinks"),
               ("same-gen, removed+truncated", "v2_nolinks_trunc"), ("same-gen, removed+length-matched", "v2_nolinks_lenmatch")]:
    d = pd.read_csv(R/f/"transfer_matrix_v2.csv").assign(rep="handcrafted"); d = d[d.src.isin(common) & d.tgt.isin(common)]
    row = [lab]
    for m in ("naive", "upper"):
        M = mats(d, "handcrafted", m, common); pt, lo, hi, _ = A.summarize(np.nanmean(M), A.cluster_mean(M, c2, t2)); row.append(f"{pt:.3f} [{lo:.3f},{hi:.3f}]")
    print(" | ".join(row))

print("\n== multi-source vs single sources, main protocol")
a68 = pd.read_csv(R/"v2_nolinks/a6_a8.csv")
for rep in ("handcrafted", "embeddings"):
    single = a68[(a68.rep == rep) & (a68.src != "multi") & (a68.method == "naive")].groupby(["tgt", "src"]).mcc.mean()
    multi = a68[(a68.rep == rep) & (a68.src == "multi") & (a68.method == "naive")].groupby("tgt").mcc.mean()
    best, avg = single.groupby("tgt").max(), single.groupby("tgt").mean()
    print(f"{rep}: multi {multi.mean():.3f}; mean single {avg.mean():.3f}; mean best single {best.mean():.3f}; "
          f"multi > avg single on {(multi > avg).sum()}/{len(multi)}; multi >= best single on {(multi >= best).sum()}/{len(multi)}")
