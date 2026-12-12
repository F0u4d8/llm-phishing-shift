"""A9 on the main (no-link) protocol: multi-source controls, both representations, same splits as a6_a8 (naive + ceiling,
with the A8 low-prevalence metrics). For each target b (never itself in the training pool):
  multi_size   all 22 other domains, but only as many messages per class as an average single source side
               (drawn evenly from them)  -> diversity at equal size
  logo         leave the target's generator out (human target: no human domain)       -> unseen generator
  lolo         leave the target's language out                                          -> unseen language
  lomo         leave the target's channel out                                           -> unseen channel
(the full multi-source pool and the best-single-source comparison are in a6_a8.csv / numbers_v3.py)
Run: HF_HUB_OFFLINE=1 python3 revision/a9.py [--limit 4]  -> results/v2_nolinks/a9.csv
"""
import sys
if "--nolinks" not in sys.argv:
    sys.argv.append("--nolinks")
import time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_v2 as v2, rerun_fixed as rf, rerun_v2_ext as ext, a6_a8

PER = 300                                     # per class per source domain, as in the full multi-source pool


def pool(doms, names, keep, per=PER):
    return pd.concat([v2.side(doms[a], "src").groupby("label", group_keys=False)
                      .apply(lambda g: g.sample(min(len(g), per), random_state=0)) for a in names if keep(a)])


def eval_job(args):
    variant, b, src, tgt = args
    return [dict(r, src=variant) for r in a6_a8.eval_pair(("multi", b, src, tgt))]


def jobs_for(doms):
    names = sorted(doms); f = lambda n: n.split("|")
    size = int(np.mean([v2.side(doms[a], "src").label.value_counts().mean() for a in names]))   # avg single source, per class
    out = []
    for b in names:
        gb, lb, mb = f(b); others = [a for a in names if a != b]
        per_dom = max(1, round(size / len(others)))
        out += [("multi_size", b, pool(doms, others, lambda a: True, per_dom), v2.side(doms[b], "tgt")),
                ("logo", b, pool(doms, others, lambda a: f(a)[0] != gb), v2.side(doms[b], "tgt")),
                ("lolo", b, pool(doms, others, lambda a: f(a)[1] != lb), v2.side(doms[b], "tgt")),
                ("lomo", b, pool(doms, others, lambda a: f(a)[2] != mb), v2.side(doms[b], "tgt"))]
    return out, size


def self_check():
    d = pd.DataFrame(dict(text=[f"t{i}" for i in range(8)], label=[1, 0] * 4, scen="na"))
    doms = {"x|en|sms": d, "y|en|sms": d.assign(text=d.text + "y"), "x|fr|email": d.assign(text=d.text + "f")}
    js, size = jobs_for(doms)
    logo = next(j for j in js if j[0] == "logo" and j[1] == "x|en|sms")
    assert set(logo[2].text.str[-1]) == {"y"} and size == 4         # only the other generator's domain


if __name__ == "__main__":
    self_check(); a6_a8.self_check(); v2.self_check()
    doms = v2.build_domains(); t = time.time(); emb = ext.embed(doms)
    print(f"embedded {len(emb)} texts in {time.time() - t:.0f}s", flush=True)
    jobs, size = jobs_for(doms); print(f"{len(jobs)} jobs; size-matched pool = {size} per class", flush=True)
    if "--limit" in sys.argv:
        jobs = jobs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    t = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1), initializer=ext._init, initargs=(emb,)) as ex:
        for i, r in enumerate(ex.map(eval_job, jobs)):
            rows += r
            if i % 10 == 0:
                print(f"{i}/{len(jobs)} jobs  {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = v2.OUT / ("a9_smoke.csv" if "--limit" in sys.argv else "a9.csv"); df.to_csv(out, index=False)
    print("done", len(df), "rows", f"{time.time() - t:.0f}s ->", out)
