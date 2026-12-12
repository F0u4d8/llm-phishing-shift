"""Reviewer items A5 + A10, computed from existing transfer matrices (no reruns).

A10  regime x endpoint table: LLM->LLM, LLM->human, human->LLM, human->human reported separately.
A5   two-way cluster bootstrap over source and target domains (transfers sharing a domain are dependent):
     95% CIs for headline means and for method differences, bootstrap p-values, Holm across the test family.

Run:  python3 revision/analysis_a5_a10.py [results/v2_nolinks]   -> <dir>/analysis/{a10_regime_endpoint,a5_means,a5_tests}.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
B = 10000
SEED = 0


def endpoint(a, b):
    k = lambda x: "human" if x.startswith("human|") else "LLM"
    return f"{k(a)}->{k(b)}"


def load(d):
    a = pd.read_csv(d / "transfer_matrix_v2.csv").assign(rep="handcrafted")
    frames = [a]
    if (d / "transfer_matrix_ext.csv").exists():
        frames.append(pd.read_csv(d / "transfer_matrix_ext.csv"))
    df = pd.concat(frames, ignore_index=True)
    return df[df.src != "multi"], df[df.src == "multi"]


def pair_matrix(df, names):
    """Seed-averaged value per (src, tgt) as an n x n matrix, NaN where missing."""
    m = df.groupby(["src", "tgt"]).mcc.mean().unstack()
    return m.reindex(index=names, columns=names).to_numpy(dtype=float)


def boot_draws(n, rng):
    """Multiplicity of each domain in B independent resamples (B x n)."""
    return np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(B)]).astype(float)


def cluster_mean(M, cs, ct):
    """Two-way cluster bootstrap of the mean of M over (src, tgt) cells: one value per draw."""
    mask = ~np.isnan(M)
    M0 = np.where(mask, M, 0.0)
    num = np.einsum("bs,st,bt->b", cs, M0, ct)
    den = np.einsum("bs,st,bt->b", cs, mask.astype(float), ct)
    return num / np.where(den > 0, den, np.nan)


def summarize(point, draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    p = 2 * min(np.nanmean(draws <= 0), np.nanmean(draws >= 0))
    return point, lo, hi, max(p, 1 / B)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def self_check():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.RandomState(1)
    M = np.full((4, 4), 0.5); np.fill_diagonal(M, np.nan)
    cs, ct = boot_draws(4, rng)[:50], boot_draws(4, rng)[:50]
    assert np.allclose(cluster_mean(M, cs, ct)[~np.isnan(cluster_mean(M, cs, ct))], 0.5)   # constant -> no spread
    assert endpoint("human|en|sms", "gpt-5.5|ar|email") == "human->LLM"


def main(d):
    out = d / "analysis"; out.mkdir(exist_ok=True)
    pairs, multi = load(d)
    pairs = pairs.assign(endpoint=[endpoint(a, b) for a, b in zip(pairs.src, pairs.tgt)])

    # ---- A10 ----
    keep = pairs.method.isin(["naive", "upper", "coral", "selftrain"])
    a10 = (pairs[keep].groupby(["rep", "method", "regime", "endpoint", "src", "tgt"]).mcc.mean()
           .groupby(["rep", "method", "regime", "endpoint"]).agg(mean_mcc="mean", n_pairs="size").reset_index())
    a10.to_csv(out / "a10_regime_endpoint.csv", index=False)

    # ---- A5 ----
    names = sorted(set(pairs.src) | set(pairs.tgt))
    rng = np.random.RandomState(SEED)
    cs, ct = boot_draws(len(names), rng), boot_draws(len(names), rng)
    mats = {(r, m): pair_matrix(g, names) for (r, m), g in pairs.groupby(["rep", "method"])}
    means = []
    for (r, m), M in sorted(mats.items()):
        pt, lo, hi, _ = summarize(np.nanmean(M), cluster_mean(M, cs, ct))
        means.append(dict(rep=r, method=m, mean_mcc=pt, ci_lo=lo, ci_hi=hi, n_pairs=int((~np.isnan(M)).sum())))
    if len(multi):                                 # one row per target: one-way bootstrap over targets
        idx = {n: i for i, n in enumerate(names)}
        for (r, m), g in multi.groupby(["rep", "method"]):
            v = np.full(len(names), np.nan)
            for t, x in g.groupby("tgt").mcc.mean().items():
                v[idx[t]] = x
            dr = (ct @ np.nan_to_num(v)) / (ct @ (~np.isnan(v)).astype(float))
            pt, lo, hi, _ = summarize(np.nanmean(v), dr)
            means.append(dict(rep=r, method=f"multi_{m}", mean_mcc=pt, ci_lo=lo, ci_hi=hi, n_pairs=int((~np.isnan(v)).sum())))
    pd.DataFrame(means).to_csv(out / "a5_means.csv", index=False)

    tests = []
    def diff(label, A, Bm):
        D = A - Bm
        pt, lo, hi, p = summarize(np.nanmean(D), cluster_mean(D, cs, ct))
        tests.append(dict(test=label, diff=pt, ci_lo=lo, ci_hi=hi, p_boot=p, n_pairs=int((~np.isnan(D)).sum())))
    for (r, m), M in sorted(mats.items()):
        if m != "naive" and (r, "naive") in mats:
            diff(f"{r}: {m} - naive", M, mats[(r, "naive")])
    if ("embeddings", "naive") in mats:
        diff("naive: embeddings - handcrafted", mats[("embeddings", "naive")], mats[("handcrafted", "naive")])
    t = pd.DataFrame(tests); t["p_holm"] = holm(t.p_boot)
    t.to_csv(out / "a5_tests.csv", index=False)
    print(pd.DataFrame(means).round(3).to_string(index=False)); print(); print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    self_check()
    for arg in (sys.argv[1:] or ["results/v2_nolinks"]):
        print(f"===== {arg}"); main(ROOT / arg)
