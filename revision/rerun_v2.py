"""JISA v2 rerun: same-generator legit + URL normalization + balanced generator domains.

Changes vs rerun_fixed.py (everything else, incl. eval_pair, is reused unchanged):
  1. AUTHOR CONFOUND: a generator domain is now phishing + legit from the SAME generator
     (data/generated/legit_<gen>_<lang>_<mod>.csv), not human legit. Human domains keep human data.
  2. URL LEAK: generated phishing writes links as hxxp://...[.]tld, generated legit as https://...[.]tld,
     real data as plain URLs. Every URL (any scheme, www., or defanged x[.]y) becomes one shared token
     for every class and source, so link *format* can no longer separate the classes.
  3. BALANCE: each generator domain is trimmed to k = min(#phish, #legit, CAP) per class.
  4. FR-SMS generator cells are back (they now have a legit class); there is still no human FR-SMS.
  5. Scenario split extended to legit topics: s01-s09 / b01-b09 on the source side, s10-s18 / b10-b18 on target.

Run:  python3 revision/rerun_v2.py [--nolinks]  -> results/v2/*.csv  (or results/v2_nolinks/ for the link-stripped ablation)
"""
import re, sys, time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_fixed as rf

ROOT = rf.ROOT
NOLINKS = "--nolinks" in sys.argv   # ablation: delete every link, so link presence can't be used either
LENMATCH = "--lenmatch" in sys.argv  # ablation: equalize per-class length distributions so length can't be used
TRUNCONLY = "--truncate" in sys.argv and not LENMATCH  # control arm: same truncation as --lenmatch, no length matching
CUT = LENMATCH or TRUNCONLY
HUMANLEGIT = "--humanlegit" in sys.argv  # A3: CSNT-style domains (LLM phishing + disjoint human legit), same code/seeds
LINKMATCH = "--linkmatch" in sys.argv   # A4: links kept as one token, link prevalence equalised between classes
assert not (LINKMATCH and (NOLINKS or CUT or HUMANLEGIT)), "--linkmatch is its own protocol"
OUT = ROOT / "results" / (("v2_nolinks" if NOLINKS else "v2") + ("_lenmatch" if LENMATCH else "_trunc" if TRUNCONLY else "") + ("_humanlegit" if HUMANLEGIT else "") + ("_linkmatch" if LINKMATCH else ""))
OUT.mkdir(parents=True, exist_ok=True)
LEN_STEP = 0.15                      # log-length bin width: classes matched to within ~15% length
TRUNC = {"email": 80, "sms": 40}     # --lenmatch first cuts every message to its opening, then matches what is left
                                     # (matching alone empties opus en/fr email; these values keep all 23 domains)
CAP = rf.CAP
SRC_SCEN = {f"{p}{i:02d}" for p in "sb" for i in range(1, 10)}
URL_RE = re.compile(r"(?:h[tx]{2}ps?://|www\.)\S+|[\w.-]+\[\.\]\S*"
                    + (r"|\[URL\]|<URL>|&lt;URL&gt;" if LINKMATCH else ""), re.I)   # A4: corpus URL placeholders count as links
URL_TOKEN = " " if NOLINKS else " http://url "   # one shared token; the notebook's link-count feature still counts it once


def norm_urls(s):
    return re.sub(r"\s+", " ", URL_RE.sub(URL_TOKEN, s)).strip()


def load_generated():
    rows = []
    for f in sorted((ROOT / "data" / "generated").glob("*.csv")):
        label, stem = (0, f.stem[len("legit_"):]) if f.stem.startswith("legit_") else (1, f.stem)
        gen, lang, mod = stem.rsplit("_", 2)
        df = pd.read_csv(f, engine="python", on_bad_lines="skip")
        df.columns = [c.strip().lower() for c in df.columns]
        if "body" in df.columns:
            text = df["subject"].fillna("").astype(str) + "  " + df["body"].fillna("").astype(str)
        else:
            text = df[next(c for c in ("message", "text", "full_text") if c in df.columns)].astype(str)
        rows.append(pd.DataFrame(dict(text=text.str.strip(), label=label,
                                      scen=df["scenario_id"].astype(str).str[:3],
                                      generator=gen, lang=lang, modality=mod)))
    g = pd.concat(rows, ignore_index=True)
    assert g.scen.str.match(r"^[sb]\d\d$").all(), g[~g.scen.str.match(r"^[sb]\d\d$")].head()
    g["text"] = g.text.map(norm_urls)
    return g[g.text.str.len() >= 15]


def build_domains():
    real = rf._lib()["load_all_real"]()
    real = real.assign(text=real.text.astype(str).map(norm_urls)).drop_duplicates("text")
    gen = load_generated().drop_duplicates("text")
    gen = gen[~gen.text.isin(real.text)]
    doms = {}
    if HUMANLEGIT:
        return human_legit_domains(real, gen)
    for (lang, mod), r in real.groupby(["lang", "modality"]):
        cls = [c.sample(min(len(c), CAP), random_state=0) for _, c in r.groupby("label")]
        doms[f"human|{lang}|{mod}"] = pd.concat(cls).assign(scen="na")
    for (g_, lang, mod), d in gen.groupby(["generator", "lang", "modality"]):
        ph, lg = d[d.label == 1], d[d.label == 0]
        k = min(len(ph), len(lg), CAP)
        doms[f"{g_}|{lang}|{mod}"] = pd.concat([ph.sample(k, random_state=0), lg.sample(k, random_state=0)])
    for k_, d in doms.items():
        doms[k_] = d[["text", "label", "scen"]].reset_index(drop=True)
        if CUT:
            t = doms[k_].assign(text=doms[k_].text.str[:TRUNC[k_.rsplit("|", 1)[1]]].str.strip())
            t = t.drop_duplicates("text", keep=False)          # openings shared by several messages are dropped
            doms[k_] = length_match(t) if LENMATCH else t
        if LINKMATCH:
            doms[k_] = link_match(doms[k_])
    if CUT or LINKMATCH:                                  # an opening (or a stripped text) may also recur in another domain
        dup = pd.concat([d.text.drop_duplicates() for d in doms.values()]).value_counts()
        for k_ in doms:
            d_ = doms[k_][~doms[k_].text.isin(dup[dup > 1].index)]
            doms[k_] = length_match(d_) if LENMATCH else d_.reset_index(drop=True)
    seen = {}
    for k_, d in doms.items():
        for t in d.text:
            assert seen.setdefault(t, k_) == k_, f"text shared by {seen[t]} and {k_}"
    return doms


def human_legit_domains(real, gen):
    """A3: the CSNT protocol inside this pipeline. Each language x channel's human legit messages are shuffled and
    split into disjoint shares (human domain + one per generator); LLM domains = that generator's phishing + one share.
    FR SMS has no human legit corpus, so its LLM domains are dropped (20 domains, as in CSNT)."""
    assert not CUT, "--humanlegit is only defined for the untruncated protocols"
    gen = gen[gen.label == 1]
    doms = {}
    for (lang, mod), r in real.groupby(["lang", "modality"]):
        gens = sorted(gen[(gen.lang == lang) & (gen.modality == mod)].generator.unique())
        parts = np.array_split(r[r.label == 0].sample(frac=1, random_state=0), 1 + len(gens))
        ph = r[r.label == 1]
        doms[f"human|{lang}|{mod}"] = pd.concat([ph.sample(min(len(ph), CAP), random_state=0), parts[0].head(CAP)]).assign(scen="na")
        for g_, part in zip(gens, parts[1:]):
            p_ = gen[(gen.generator == g_) & (gen.lang == lang) & (gen.modality == mod)]
            doms[f"{g_}|{lang}|{mod}"] = pd.concat([p_.sample(min(len(p_), CAP), random_state=0), part.head(CAP).assign(scen="na")])
    doms = {k: d[["text", "label", "scen"]].reset_index(drop=True) for k, d in doms.items()}
    seen = {}
    for k_, d in doms.items():
        for t in d.text:
            assert seen.setdefault(t, k_) == k_, f"text shared by {seen[t]} and {k_}"
    return doms


def length_match(d):
    """Keep, in each (side, log-length bin), the same number of phishing and legit messages."""
    part = np.where(d.scen.eq("na"), "na", np.where(d.scen.isin(SRC_SCEN), "src", "tgt"))
    b = np.floor(np.log(d.text.str.len()) / LEN_STEP).astype(int)
    keep = []
    for _, g in d.groupby([part, b]):
        n = min((g.label == 1).sum(), (g.label == 0).sum())
        keep += [c.sample(n, random_state=0) for _, c in g.groupby("label")] if n else []
    return pd.concat(keep).reset_index(drop=True)


LINK = "http://url"


def link_match(d):
    """A4: on each side of a domain, remove the link token from randomly chosen messages of the class with the higher
    link rate until both classes have the same link rate (presence and form both equal; counts may still differ)."""
    d = d.copy()
    part = np.where(d.scen.eq("na"), "na", np.where(d.scen.isin(SRC_SCEN), "src", "tgt"))
    has = d.text.str.contains(LINK, regex=False)
    for _, g in d.groupby(part):
        rate = {c: has[g.index][g.label == c].mean() for c in (0, 1)}
        hi, lo = (1, 0) if rate[1] >= rate[0] else (0, 1)
        n = int(round((rate[hi] - rate[lo]) * (g.label == hi).sum()))
        idx = g[(g.label == hi) & has[g.index]].sample(n, random_state=0).index
        d.loc[idx, "text"] = d.loc[idx, "text"].str.replace(LINK, " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()
    d = d[d.text.str.len() >= 15]
    return d.drop_duplicates("text", keep=False).reset_index(drop=True)


def side(d, role):
    keep = d.scen.eq("na") | (d.scen.isin(SRC_SCEN) if role == "src" else ~d.scen.isin(SRC_SCEN))
    return d[keep]


def self_check():
    t = pd.DataFrame(dict(text=["a" * 30] * 3 + ["b" * 200] * 2 + ["c" * 31, "d" * 400], label=[1, 1, 1, 1, 1, 0, 0], scen="na"))
    assert sorted(length_match(t).text.str.len()) == [30, 31]   # only the same-length pair survives
    m = link_match(pd.DataFrame(dict(text=[f"pay now please {i} http://url" for i in range(10)] +
                                       [f"your statement {i} http://url" for i in range(3)] + [f"your statement {i} ok" for i in range(7)],
                                  label=[1] * 10 + [0] * 10, scen="na")))
    r = m.assign(h=m.text.str.contains(LINK, regex=False)).groupby("label").h.mean()
    assert abs(r[0] - r[1]) < 1e-9 and len(m) == 20                # both classes now 30% links
    if NOLINKS:
        assert norm_urls("go hxxp://verify-example[.]tld/x now") == "go now"
        return
    assert norm_urls("go hxxp://verify-example[.]tld/x now") == norm_urls("go https://example-bank[.]tld/a/b now")
    assert norm_urls("see www.abc.com today") == "see http://url today"
    assert norm_urls("site example-shop[.]tld/promo ok") == "site http://url ok"
    assert norm_urls("no link here") == "no link here"
    assert side(pd.DataFrame(dict(scen=["s01", "s10", "b09", "b10", "na"])), "src").scen.tolist() == ["s01", "b09", "na"]


if __name__ == "__main__":
    self_check()
    doms = build_domains()
    info = pd.DataFrame([dict(domain=k, n=len(d), phish=int(d.label.sum()), legit=int((d.label == 0).sum()),
                              median_chars=int(d.text.str.len().median()),
                              link_share_phish=round(d[d.label == 1].text.str.contains("http://url").mean(), 2),
                              link_share_legit=round(d[d.label == 0].text.str.contains("http://url").mean(), 2))
                         for k, d in doms.items()])
    info.to_csv(OUT / "domains.csv", index=False)
    print(info.to_string(index=False))
    if "--dry" in sys.argv:
        sys.exit()
    names = sorted(doms)
    jobs = [(a, b, side(doms[a], "src"), side(doms[b], "tgt")) for a in names for b in names if a != b]
    multi = [(b, pd.concat([side(doms[a], "src").groupby("label", group_keys=False)
                            .apply(lambda g: g.sample(min(len(g), 300), random_state=0))
                            for a in names if a != b]), side(doms[b], "tgt")) for b in names]
    t = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        for i, r in enumerate(ex.map(rf.eval_pair, jobs, chunksize=2)):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} pairs  {time.time() - t:.0f}s", flush=True)
        for r in ex.map(rf.eval_multi, multi):
            rows += r
    df = pd.DataFrame(rows)
    df["regime"] = [rf.regime(a, b) for a, b in zip(df.src, df.tgt)]
    df.to_csv(OUT / "transfer_matrix_v2.csv", index=False)
    print("done", len(df), "rows", f"{time.time() - t:.0f}s")
