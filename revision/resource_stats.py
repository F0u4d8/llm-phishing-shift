"""Descriptive quality statistics for every generated file (LRE dataset section), both classes, links masked.
Run: python3 revision/resource_stats.py -> results/resource_stats.csv"""
import csv, re, sys, statistics as st
from collections import Counter
from pathlib import Path
import pandas as pd
csv.field_size_limit(10**8)
ROOT = Path(__file__).resolve().parent.parent
URL = re.compile(r"(?:h[tx]{2}ps?://|www\.)\S+|[\w.-]+\[\.\]\S*", re.I)

def text_of(r, body_only=False):
    r = {k.strip().lower(): (v or "") for k, v in r.items() if k}
    return r["body"] if body_only and "body" in r else (r["subject"] + "  " + r["body"] if "body" in r else r["message"])

def sents(t):
    t = URL.sub(" ", t.replace("\\n", "\n"))
    return {s for s in (re.sub(r"\s+", " ", x).strip().lower() for x in re.split(r"[.!?؟\n]+", t)) if len(s) >= 15}

def stats(f):
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    legit = f.stem.startswith("legit_")
    gen, lang, ch = f.stem.removeprefix("legit_").rsplit("_", 2)
    T = [text_of(r) for r in rows]
    mask = [re.sub(r"\s+", " ", URL.sub(" ", t)).strip() for t in T]
    ss = [sents(text_of(r, True)) for r in rows]
    c = Counter(s for x in ss for s in x)
    occ = sum(c.values())
    scen = Counter(str(r["scenario_id"])[:3] for r in rows)
    return dict(cls="legit" if legit else "phish", generator=gen, lang=lang, channel=ch, rows=len(rows),
                unique_text=len(set(T)), unique_nolink=len(set(mask)), link_rate=round(sum(bool(URL.search(t)) for t in T)/len(T), 3),
                median_chars=st.median(map(len, mask)), sent_reuse=round(sum(v for v in c.values() if v > 1)/max(occ, 1), 3),
                scenarios=len(scen), min_per_scen=min(scen.values()), max_per_scen=max(scen.values()))

if __name__ == "__main__":
    d = pd.DataFrame([stats(f) for f in sorted((ROOT/"data/generated").glob("*.csv"))])
    assert len(d) == 36 and d.scenarios.eq(18).all()
    d.to_csv(ROOT/"results/resource_stats.csv", index=False)
    print(d.to_string(index=False)); print(d.groupby("cls")[["rows", "unique_text", "unique_nolink"]].sum())
