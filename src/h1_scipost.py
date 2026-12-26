"""H1, SciPost: is the revised version of Top-50 papers rated higher on validity?"""
import ast
import re

import numpy as np
import pandas as pd

import h1_f1000

REPORTS = "data/processed/scipost_reports.csv"
PAPERS = "data/processed/scipost_final.csv"


def main_specialty(text):
    text = str(text).strip()
    if text.startswith("["):
        items = ast.literal_eval(text)
        return str(items[0]) if items else "unknown"
    text = text.replace("Atomic, Molecular", "Atomic Molecular")
    return re.split(r"[;|,]", text)[0].strip() or "unknown"


def load():
    p = pd.read_csv(PAPERS, low_memory=False)
    p = p[p["research_journal"] == 1].drop_duplicates("thread")
    r = pd.read_csv(REPORTS, low_memory=False)
    r = r[(r["research_journal"] == 1) & r["validity"].notna()]
    print("papers:                     ", len(p))
    print("reports with a validity mark:", len(r))

    # rounds: the lowest rated version of a paper, then the next rated version
    r = r.assign(round=r.groupby("thread")["version"].rank(method="dense").astype(int))
    print("papers rated in 2+ versions: ", (r.groupby("thread")["round"].max() >= 2).sum())
    submitted = r["thread"].map(p.set_index("thread")["version"])
    r = r[r["thread"].isin(r.loc[(r["round"] == 1) & (r["version"] == submitted), "thread"])]
    print("+ first submission was rated:", (r.groupby("thread")["round"].max() >= 2).sum())

    # referees cannot be linked between rounds, so the start is the paper's mean, rounded
    mean_first = r[r["round"] == 1].groupby("thread")["validity"].mean()
    first = np.floor(mean_first + 0.5)

    p = p.rename(columns={"top50_global": "top", "last_english": "eng", "thread": "paper_id"})
    p["subject"] = p["specialties"].map(main_specialty)
    p["was_revised"] = (p["n_versions"] >= 2).astype(int)
    p["first"] = p["paper_id"].map(first)
    p = p[["paper_id", "top", "eng", "subject", "year", "n_authors", "was_revised", "first"]]

    d = r.loc[r["round"] == 2, ["thread", "validity"]].rename(
        columns={"thread": "paper_id", "validity": "revised"})
    d = d.merge(p.drop(columns="was_revised"), on="paper_id")
    print("reports on the revision:     ", len(d))
    d = d.dropna().reset_index(drop=True)
    print("+ institution and country:   ", len(d), " <- used in the model")
    print("  papers:", d["paper_id"].nunique())
    print("  first validity:", d["first"].astype(int).value_counts().sort_index().to_dict())
    print("  specialties:", d["subject"].value_counts().to_dict())

    varies = d.groupby("first")["revised"].transform("nunique") > 1
    if not varies.all():
        print("  dropped, second mark never varies:", (~varies).sum())
    return p, d[varies].reset_index(drop=True)


if __name__ == "__main__":
    # same model, tests and OSF lock as for F1000Research, only the data differ
    h1_f1000.load = load
    h1_f1000.main()
