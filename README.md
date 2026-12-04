# Detecting Bias in Project Evaluations with Machine Learning and LLMs

Master's thesis, Faculty of Informatics and Statistics, Prague University of Economics and Business (VŠE).
Author: Vlada Indiukova · Supervisor: Barbara Moreová · Status: work in progress (December 2026)

## What this project studies

Peer review decides which papers are published and which projects are funded, and large language
models (LLMs) are increasingly used to assist or replace reviewers. It is well documented that
reviewers favour authors from prestigious institutions. This thesis asks **how** such bias enters an
evaluation, and whether human and LLM reviewers fail in the same way:

| | Research question | Human review data | LLM experiment |
|---|---|---|---|
| RQ1 | **Halo:** does a reviewer's rating of the language spill over to the rating of validity and significance? Does prestige act more on subjective criteria? | SciPost (per-report ratings incl. grammar), NLPeer COLING/ACL | Same manuscript with degraded English |
| RQ2 | **Revision:** at the same initial assessment, do prestigious or English-speaking authors gain more after revision? | eLife (v1 → final assessment), F1000 (same reviewer v1 → v2), SciPost (v1 → v2) | Version 1 vs 2 × high/low prestige affiliation |
| RQ3 | **Interdisciplinarity:** is interdisciplinary work rated lower in ML, biology/medicine and physics? | eLife, F1000, SciPost, ICLR | Mono/interdisciplinary framing × reviewer role |

The prestige effect at ICLR is replicated as a baseline. The analysis plan is preregistered on OSF
before the confirmatory analyses are run (link will be added).

## Data

Data are **not included** in this repository (size and third-party licences). The scripts download
them from public APIs; NLPeer is available on request from TUdatalib (TU Darmstadt).

| Dataset | Field | Size | Source |
|---|---|---|---|
| ICLR 2018–2026 | Machine learning | 42,253 reviewed papers | OpenReview API (login required) |
| eLife Reviewed Preprints 2023–2026 | Biology | 4,938 preprints | eLife API |
| SciPost Physics / Physics Core | Physics | 3,526 papers, 11,392 referee reports | SciPost API |
| F1000Research 2012–2022 | Medicine, biology | 4,973 papers, 14,125 reviews | NLPeer (Dycke et al., 2023) |
| COLING 2020, ACL 2017, ARR 2022 | NLP | 701 papers | NLPeer |

Affiliations, countries, institutional prestige (OpenAlex h-index, global top 50) and topics are
added from [ROR](https://ror.org) and [OpenAlex](https://openalex.org).

**Privacy.** Reviewer names and review texts are not stored in any processed table. Where the same
reviewer must be linked across versions (F1000), names are replaced by a salted hash; the salt stays
on the author's machine.

## Pipeline

Run all scripts from the repository root.

| Step | Script | Output (in `data/processed/` or `results/`) |
|---|---|---|
| ICLR download | `src/download_iclr.py`, `src/download_openreview.py` | `iclr_<year>_papers.csv` |
| ICLR affiliations + dataset | `src/get_affiliations.py`, `src/build_dataset.py` | `iclr_all.csv` |
| ICLR prestige baseline | `src/analysis_prestige.py` | `prestige_by_year.csv`, `prestige_models.txt` |
| eLife | `src/download_elife.py download/build`, `src/match_ror_elife.py match/build` | `elife_all_ror.csv` |
| SciPost | `src/download_scipost.py download/build`, `src/openalex_scipost.py fetch/build`, `src/scipost_reports.py build` | `scipost_all_oa.csv`, `scipost_reports.csv` |
| NLPeer / F1000 | `src/prepare_nlpeer.py unpack/build`, `src/check_nlpeer_columns.py`, `src/openalex_f1000.py fetch/build` | `nlpeer_reviews.csv`, `f1000_papers_oa.csv` |
| Common prestige and interdisciplinarity | `src/prestige_openalex.py topics/institutions/build` | `elife_final.csv`, `scipost_final.csv`, `f1000_final.csv` |

Downloads are resumable: every API response is cached, and re-running a script fetches only what is
missing. For OpenAlex, set `OPENALEX_MAILTO` to your e-mail address.

## Repository structure

```
src/        scripts (download, build, enrich, analyse)
results/    summaries and model outputs (small text/CSV files)
data/raw/        downloaded data (not in git)
data/processed/  analysis tables (not in git)
```


## Requirements

Python 3.11+, `pandas`, `numpy`, `requests`, `statsmodels`, `scipy`.
