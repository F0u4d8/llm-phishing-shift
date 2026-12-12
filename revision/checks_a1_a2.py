"""Reviewer checks A1 + A2 on the main (no-link) protocol. Same domains, seeds and splits as rerun_v2 / rerun_v2_ext.

A1  identity transfers: each domain's source side -> its own target side (scenario shift only, no G/L/M shift).
    Human domains have no scenarios, so they are split 50/50 at random (seed 0) into a source and a target half.
    Rep A: rf.eval_pair (naive/coral/selftrain/upper/few-shot). Rep B: rerun_v2_ext.eval_pair_ext (embeddings rows).
A2  residual class cues: logistic regression on length only (chars, words) and on the 10 surface features only,
    (a) in-topic (target half, 50/50 split, like the ceiling) and (b) across topics (source side -> target side).
    Plus per-class median length per domain, and the language-only regime split into EN<->FR vs pairs with AR.

Run:  python3 revision/checks_a1_a2.py   -> results/v2_nolinks/checks/*.csv
"""
import sys
sys.argv.append("--nolinks")                      # main protocol; rerun_v2 reads this at import
import time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_v2 as v2, rerun_fixed as rf, rerun_v2_ext as ext

OUT = v2.OUT / "checks"; OUT.mkdir(exist_ok=True)


def identity_sides(name, d):
    if d.scen.eq("na").all():                      # human: random halves, so source and target never share a text
        idx = np.random.RandomState(0).permutation(len(d)); h = len(d) // 2
        return d.iloc[idx[:h]], d.iloc[idx[h:]]
    return v2.side(d, "src"), v2.side(d, "tgt")


def probe(tr, te, feats):
    F = lambda df: np.vstack([feats(t) for t in df.text])
    sc = StandardScaler().fit(F(tr))
    m = LogisticRegression(max_iter=1000).fit(sc.transform(F(tr)), tr.label.values)
    s = m.predict_proba(sc.transform(F(te)))[:, 1]
    return matthews_corrcoef(te.label, s >= 0.5), roc_auc_score(te.label, s)


def self_check():
    d = pd.DataFrame(dict(text=[f"t{i}" for i in range(10)], label=[0, 1] * 5, scen="na"))
    a, b = identity_sides("h", d)
    assert not set(a.text) & set(b.text) and len(a) + len(b) == 10
    rng = np.random.RandomState(0)
    tr = pd.DataFrame(dict(text=["x" * n for n in rng.randint(1, 50, 200)])); tr["label"] = (tr.text.str.len() > 25).astype(int)
    assert probe(tr, tr, lambda t: [len(t)])[0] > 0.9   # a pure length cue is found


if __name__ == "__main__":
    self_check()
    L = rf._lib()
    doms = v2.build_domains()
    names = sorted(doms)
    length = lambda t: [len(t), len(t.split())]

    # ---- A2: residual-cue probes + per-class lengths ----
    rows = []
    for n in names:
        d = doms[n]; src, tgt = identity_sides(n, d)
        r = dict(domain=n, med_chars_phish=int(d[d.label == 1].text.str.len().median()),
                 med_chars_legit=int(d[d.label == 0].text.str.len().median()))
        for fname, f in (("len", length), ("surface", L["numeric_features"])):
            m_in, a_in = [], []
            for seed in rf.SEEDS:                        # same 50/50 target split as the ceiling
                idx = np.random.RandomState(seed).permutation(len(tgt)); cut = len(tgt) // 2
                mm, aa = probe(tgt.iloc[idx[cut:]], tgt.iloc[idx[:cut]], f); m_in.append(mm); a_in.append(aa)
            r[f"{fname}_intopic_mcc"], r[f"{fname}_intopic_auc"] = np.mean(m_in), np.mean(a_in)
            r[f"{fname}_xtopic_mcc"], r[f"{fname}_xtopic_auc"] = probe(src, tgt, f)
        rows.append(r)
    cues = pd.DataFrame(rows); cues.to_csv(OUT / "a2_cue_probes.csv", index=False)

    # ---- A1: identity transfers, Rep A ----
    t = time.time(); ident = []
    for n in names:
        src, tgt = identity_sides(n, doms[n])
        ident += [dict(r, rep="handcrafted") for r in rf.eval_pair((n, n, src, tgt))]
    print(f"A1 rep A done {time.time() - t:.0f}s", flush=True)

    # ---- A1: identity transfers, Rep B (embed only the texts we need) ----
    from sentence_transformers import SentenceTransformer
    texts = sorted({x for d in doms.values() for x in d.text})
    vecs = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu").encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    ext._init(dict(zip(texts, np.asarray(vecs, dtype=float))))
    for n in names:
        src, tgt = identity_sides(n, doms[n])
        ident += [r for r in ext.eval_pair_ext((n, n, src, tgt)) if r["rep"] == "embeddings"]
    print(f"A1 rep B done {time.time() - t:.0f}s", flush=True)
    ident = pd.DataFrame(ident); ident.to_csv(OUT / "a1_identity.csv", index=False)

    # ---- summaries ----
    main = pd.read_csv(v2.OUT / "transfer_matrix_v2.csv")
    extm = pd.read_csv(v2.OUT / "transfer_matrix_ext.csv")
    main["rep"] = "handcrafted"
    allx = pd.concat([main[main.src != "multi"], extm[extm.rep == "embeddings"]])
    cross = allx.groupby(["rep", "method", "tgt"]).mcc.mean().rename("cross_mean")
    idm = ident.groupby(["rep", "method", "tgt"]).mcc.mean().rename("identity")
    comp = pd.concat([idm, cross], axis=1).reset_index()
    comp["kind"] = np.where(comp.tgt.str.startswith("human"), "human", "llm")
    comp.to_csv(OUT / "a1_identity_vs_cross.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nA1: mean MCC by target, identity (scenario shift only) vs cross-domain (G/L/M + scenario)")
    print(comp[comp.method.isin(["naive", "coral", "selftrain", "upper"])]
          .groupby(["rep", "method", "kind"])[["identity", "cross_mean"]].mean().round(3).to_string())
    print("\nA1 per domain (Rep A naive / upper):")
    print(comp[(comp.rep == "handcrafted") & comp.method.isin(["naive", "upper"])]
          .pivot_table(index="tgt", columns="method", values=["identity", "cross_mean"]).round(3).to_string())
    print("\nA2 cue probes (MCC; in-topic = like the ceiling, x-topic = source side -> target side):")
    print(cues.round(3).to_string(index=False))
    print("\nA2 means:", cues[[c for c in cues if c.endswith("_mcc")]].mean().round(3).to_dict())
    lang = main[(main.src != "multi") & (main.regime == "language") & (main.method == "naive")].copy()
    lang["pair"] = np.where(lang.src.str.contains("|ar|", regex=False) | lang.tgt.str.contains("|ar|", regex=False), "with AR", "EN<->FR")
    print("\nA2 language-only regime, Rep A naive:", lang.groupby("pair").mcc.agg(["mean", "count"]).round(3).to_dict())
