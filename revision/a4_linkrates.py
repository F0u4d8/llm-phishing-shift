"""A4 (part 2): raw link rates in the human corpora, before any normalization, and URL placeholders left by upstream
anonymization (e.g. MeAJOR's [URL]). Run: python3 revision/a4_linkrates.py -> results/a4_human_linkrates.csv"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_fixed as rf

PATS = {"url": r"(?:h[tx]{2}ps?://|www\.)\S+", "bare_domain": r"\b[\w-]+\.(?:com|net|org|fr|co|uk|info|biz|ly|me|dz|sa|eg)\b",
        "placeholder": r"\[URL\]|<URL>|&lt;URL&gt;"}

if __name__ == "__main__":
    r = rf._lib()["load_all_real"]().drop_duplicates("text"); r["text"] = r.text.astype(str)
    rows = [dict(lang=l, modality=m, label=y, n=len(g), **{k: round(g.text.str.contains(p).mean(), 3) for k, p in PATS.items()})
            for (l, m, y), g in r.groupby(["lang", "modality", "label"])]
    out = pd.DataFrame(rows); out.to_csv(rf.ROOT / "results" / "a4_human_linkrates.csv", index=False); print(out.to_string(index=False))
