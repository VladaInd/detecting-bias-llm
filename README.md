# Detecting Bias in Project Evaluations with Machine Learning and LLMs

Code for a master's thesis at the Faculty of Informatics and Statistics, Prague University of Economics and Business. Work in progress.

## About

Peer review decides which papers get published and which projects get funded. It is known that reviewers often rate authors from prestigious institutions better. Less is known about how this happens, and whether large language models (LLMs), which are now used to help write reviews, behave the same way.

The project looks at three questions:

1. **Revision.** If two papers get the same first assessment, do authors from prestigious or English-speaking institutions get more credit after they revise the paper?
2. **Halo.** If a reviewer rates the grammar of a paper lower than the other reviewers, do they also rate its validity lower? In grant review, does the rating of the applicant spill over to the rating of the project?
3. **Humans and LLMs.** Do LLMs show the same patterns when they review the same papers, with the author's affiliation and the quality of the English changed?

Public reviews are used for the first two questions. The third is a controlled experiment with LLMs. The prestige effect at ICLR is replicated as a check of the data.

The hypotheses and analysis plan are preregistered on OSF before the main analyses are run (link will be added).

## Data

The data are not stored in this repository, because of their size and the licences of the sources. The scripts download everything from public APIs. NLPeer can be requested from TUdatalib (TU Darmstadt).

| Dataset | Field | What is used | Source |
|---|---|---|---|
| ICLR 2018–2026 | Machine learning | 42,253 reviewed papers | OpenReview API (login needed) |
| eLife Reviewed Preprints 2023–2026 | Biology | 4,938 preprints, assessments of the first and revised version | eLife API |
| SciPost Physics and Physics Core | Physics | 3,526 papers, referee ratings incl. grammar and validity | SciPost API |
| F1000Research 2012–2022 | Medicine, biology | 4,951 papers, verdicts of the same reviewer on several versions | NLPeer (Dycke et al., 2023) |
| COLING 2020, ACL 2017, CoNLL 2016, ARR 2022 | NLP | 610 papers, descriptive only | NLPeer |
| NIH R01 2014–2016 | Grants, biomedicine | 13,221 reviews of 4,554 applications, criterion scores | Erosheva et al. (2020), OSF 4d6rx |
| AIBS 2014, 2015, 2017 | Grants, biomedicine | 216 reviews of 72 applications | Gallo (2021), figshare 12728087 |

Affiliations, countries and institution prestige (top 50 institutions by OpenAlex h-index) are added from [ROR](https://ror.org) and [OpenAlex](https://openalex.org).

**Privacy.** Reviewer names and review texts are not kept in the processed tables. For F1000Research, where the same reviewer has to be matched across versions, names are replaced by a salted hash, and the salt is not shared.

## How to run

Run all scripts from the repository root.

| Step | Script | Output (in `data/processed/` or `results/`) |
|---|---|---|
| ICLR download | `src/download_iclr.py`, `src/download_openreview.py` | `iclr_<year>_papers.csv` |
| ICLR affiliations and dataset | `src/get_affiliations.py`, `src/build_dataset.py` | `iclr_all.csv` |
| ICLR prestige baseline | `src/analysis_prestige.py` | `prestige_by_year.csv`, `prestige_models.txt` |
| eLife | `src/download_elife.py download/build`, `src/match_ror_elife.py match/build` | `elife_all_ror.csv` |
| SciPost | `src/download_scipost.py download/build`, `src/openalex_scipost.py fetch/build`, `src/scipost_reports.py build` | `scipost_all_oa.csv`, `scipost_reports.csv` |
| NLPeer / F1000 | `src/prepare_nlpeer.py unpack/build`, `src/check_nlpeer_columns.py`, `src/openalex_f1000.py fetch/build` | `nlpeer_reviews.csv`, `f1000_papers_oa.csv` |
| Prestige for all journals | `src/prestige_openalex.py topics/institutions/build` | `elife_final.csv`, `scipost_final.csv`, `f1000_final.csv` |
| Grant data | `src/download_grants.py`, `src/inspect_grants.py`, `src/build_grants.py` | `nih_reviews.csv`, `aibs_reviews.csv` |
| Figures | `src/make_figures.py` | `results/figures/*.png` |

Downloads can be resumed. API responses are cached, so running a script again only fetches what is missing. For OpenAlex, set `OPENALEX_MAILTO` to your e-mail address.

## Structure

```
src/             scripts (download, build, enrich, analyse)
results/         summaries, model outputs and figures
data/raw/        downloaded data (not in git)
data/processed/  analysis tables (not in git)
```

## Requirements

Python 3.11+, `pandas`, `numpy`, `requests`, `statsmodels`, `scipy`, `matplotlib`.