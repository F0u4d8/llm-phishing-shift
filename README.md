# Lightweight LLM-Phishing Detection under Generator, Language and Channel Shift

Code, generated data, and results for:

1. M. F. Mahkouka, S. Benkrama, M. A. Kenanda. *When Lightweight Phishing Detectors Meet Unseen LLMs and Languages: A Label-Free Domain Adaptation Study.* CSNT 2026, Mostaganem, Algeria. → **v1** (`revision/rerun_fixed.py`, `results/revision/`)
2. The extended journal version (under submission). → **v2** (`revision/rerun_v2*.py`, `results/v2*/`)

A lightweight CPU detector is trained on one domain and tested on another. A domain is an (author, language, channel) triple: authors = human or one of three LLMs (DeepSeek-V3, GPT-5.5, Claude Opus 4.8); languages = English, French, Arabic; channels = email, SMS. The study compares naive transfer, CORAL, PCA-CORAL, importance weighting, self-training, few-shot target labels, a multi-source baseline, and a full-supervision upper bound. Two representations are used: (A) surface features + character n-grams and (B) frozen multilingual MiniLM embeddings. Scores are MCC and ROC-AUC.

## What changed in v2
- **Same-author domains.** Each LLM domain now pairs one generator's phishing with *legitimate* messages written by the same generator (`data/generated/legit_*`). This removes the human-versus-LLM authorship contrast found in v1. French SMS is restored.
- **Link-format leak removed.** Every URL is replaced by one shared token (or deleted, in the main `--nolinks` protocol).
- **Shortcut and robustness checks** (A1–A10): identity transfers, cue probes, length truncation and matching, link-rate matching, CSNT-style human-legit arm, cluster bootstrap with Holm correction, low prevalence, regime × endpoint.

## Layout

| Path | Content |
|---|---|
| `data/generated/<gen>_<lang>_<channel>.csv` | LLM-generated phishing, 18 pretext scenarios s01–s18 |
| `data/generated/legit_<gen>_<lang>_<channel>.csv` | LLM-generated legitimate messages, 18 topics b01–b18 |
| `jisa_legit_generation_prompts.md` | Prompts and topic list used for the legitimate messages |
| `phishing_uda.ipynb` | Original pipeline: data normalisation, features, CORAL, self-training, phishing prompts |
| `revision/rerun_fixed.py` | v1 (CSNT) corrected experiment |
| `revision/rerun_v2.py`, `rerun_v2_ext.py` | v2 main grid and extensions (Rep B, PCA-CORAL, importance weighting, few-shot, multi-source) |
| `revision/checks_a1_a2.py`, `analysis_a5_a10.py`, `a4_linkrates.py`, `a6_a8.py`, `a7.py`, `a9.py` | Review analyses A1–A10 |
| `revision/resource_stats.py` | Per-file quality report (duplicates, link rate, length, sentence reuse) → `results/resource_stats.csv` |
| `revision/scenario_split.py`, `scenario_split_ci.py` | Scenario-disjoint target splits, and removal of punctuation left by deleted links |
| `revision/make_figs*.py`, `numbers_v3.py`, `summarize_a4_a7_a9.py` | Figures and every number quoted in the papers |
| `revision/*.sh` | The run queues actually used |
| `results/revision/` | v1 results |
| `results/v2/` (links as token), `v2_nolinks/` (**main**), `v2_nolinks_trunc/`, `v2_nolinks_lenmatch/`, `v2_linkmatch/`, `v2_humanlegit/`, `v2_nolinks_humanlegit/` | v2 protocols and their analyses |
| `jisa_submission/figures/` | Journal figures |

## Human corpora (not redistributed)
Download from the sources below, then run the notebook's data-preparation cell (Part 1b). It writes `data/real/{lang}_{channel}.csv`.

| Domain | Source |
|---|---|
| EN email | TREC 2005–2007 emails in the MeAJOR release — https://zenodo.org/records/18471483 |
| EN SMS | UCI SMS Spam Collection — https://archive.ics.uci.edu/dataset/228 |
| FR email | https://www.kaggle.com/datasets/kinoux/french-spamham-detection-free |
| AR email | https://www.kaggle.com/datasets/zeyadkarim/arabic-phishing-dataset-10k-csv (280 unique messages after deduplication) |
| AR SMS | https://www.kaggle.com/datasets/sultannizar/arabic-phishing-dataset |

In the human corpora the positive class is spam, including phishing. There is no human French SMS corpus.

## Reproduce

```bash
pip install -r requirements.txt
python3 revision/rerun_v2.py --nolinks        # main v2 protocol
python3 revision/rerun_v2_ext.py --nolinks    # Rep B and extended methods (set HF_HUB_OFFLINE=1 once MiniLM is cached)
python3 revision/checks_a1_a2.py --nolinks
python3 revision/analysis_a5_a10.py results/v2_nolinks
python3 revision/make_figs_v2.py && python3 revision/make_figs_v3.py
python3 revision/resource_stats.py
python3 revision/scenario_split.py            # random vs scenario-disjoint target splits
python3 revision/scenario_split.py --clean --repA
python3 revision/scenario_split.py --clean --repB
python3 revision/scenario_split.py --clean --humanlegit --repA
python3 revision/scenario_split_ci.py         # confidence intervals for the four runs above
```
Other protocols use the flags `--truncate`, `--lenmatch`, `--linkmatch`, `--humanlegit` (see each script's docstring and `revision/*.sh`). v1: `python3 revision/rerun_fixed.py && python3 revision/make_figs.py`. Full runs take about 1–3 h each on an 8-core Apple M3.

## Leakage controls
- Exact duplicates are removed within and across all corpora.
- Legitimate messages belong to exactly one domain.
- The source side uses scenarios s01–s09 and topics b01–b09; the target side uses s10–s18 and b10–b18.
- The target is split 50/50 into an unlabelled pool (used for adaptation) and a held-out test half (used for every score). The seeds control this split.

**Known limits of these controls**
- The random 50/50 target split shares scenarios between the pool and the test half. With 100 labelled target messages, the multilingual encoder scores 0.89 MCC on transfers into generated domains under the random split, but 0.57 when pool and test scenarios are disjoint. Prefer the scenario-disjoint split when target labels are used.
- The GPT-5.5 and Opus 4.8 phishing files reuse many sentences (57–90% of sentence occurrences; see `results/resource_stats.csv`).
- Deleting links leaves a trailing colon in 73% of generated phishing SMS, against 3% of legitimate SMS. Use `--clean` to remove it; the effect on naive transfer is small.

## Licence
- **Code:** MIT (`LICENSE`).
- **Generated data and prompts:** **research-only licence** (`DATA_LICENSE.md`). Use is limited to non-commercial research and education on phishing defence; sending the messages to real people is prohibited. Files published here before 12 December 2026 were released under CC BY 4.0.
- The messages are synthetic, contain only defanged placeholder links, and contain no real personal data.
