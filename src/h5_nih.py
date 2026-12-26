"""H5, NIH grants: does a better mark for the applicant go with a better mark for the project?"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from h2_scipost import OSF_FILE, SEED, levels, ordinal_mixed, summary

DATA = "data/processed/nih_reviews.csv"
MARKS = {"INVESTIGATOR_INIT": "investigator", "APPROACH_INIT": "approach",
         "SIGNIFICANCE_INIT": "significance", "INNOVATION_INIT": "innovation",
         "ENVIRONMENT_INIT": "environment"}


def load():
    d = pd.read_csv(DATA, low_memory=False)
    print("reviews:", len(d), " applications:", d["APPLICATION_ID"].nunique())
    people = [c for c in d.columns if ("GENDER" in c.upper() or "RACE" in c.upper())
              and "REV" not in c.upper()]
    print("control columns found:", people)
    d = d.rename(columns={**MARKS, "APPLICATION_ID": "app"}).dropna(subset=list(MARKS.values()))
    d = d[d.groupby("app")["app"].transform("size") >= 2].reset_index(drop=True)
    print("with all five marks:", len(d), " applications:", d["app"].nunique(), " <- used in the model")
    print("applications where reviewers disagree on the investigator:",
          (d.groupby("app")["investigator"].nunique() > 1).sum())
    z = pd.get_dummies(d[people].astype(str), drop_first=True).astype(float)
    z = z.loc[:, z.sum() >= 30]
    return d[["app", *MARKS.values()]], (z - z.mean()).to_numpy()


def dev(d, mark):
    return (d[mark] - d.groupby("app")[mark].transform("mean")).to_numpy()


def both(d, z):
    app = pd.factorize(d["app"])[0]
    inv = dev(d, "investigator")
    others = np.column_stack([dev(d, m) for m in ("significance", "innovation", "environment")])
    return {"approach, other marks controlled":
                ordinal_mixed(levels(d["approach"]), np.column_stack([inv, others, z]), app),
            "approach minus significance":
                ordinal_mixed(levels(d["approach"] - d["significance"]), np.column_stack([inv, z]), app)}


def shuffle_investigator(d, rng):
    app = pd.factorize(d["app"])[0]
    order, place = np.lexsort((rng.random(len(d)), app)), np.argsort(app, kind="stable")
    marks = d["investigator"].to_numpy()
    mixed = marks.copy()
    mixed[place] = marks[order]
    return d.assign(investigator=mixed)


def invent_strict(d, rng):
    """Invented marks: reviewers differ in strictness, but there is no halo at all."""
    app = pd.factorize(d["app"])[0]
    n = app.max() + 1
    quality, strict = rng.normal(0, .7, n)[app], rng.normal(0, .5, len(d))
    out = d[["app"]].copy()
    for mark, mean in (("investigator", 2.2), ("approach", 4.0), ("significance", 3.0),
                       ("innovation", 3.1), ("environment", 1.8)):
        own = rng.normal(0, .5, n)[app]
        out[mark] = np.clip(np.round(mean + quality + own + strict + rng.normal(0, .8, len(d))), 1, 9)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--runs", type=int, default=100)
    a = ap.parse_args()
    if a.real and not (OSF_FILE.exists() and "osf.io" in OSF_FILE.read_text()):
        sys.exit("STOP: put the link to the submitted OSF registration in OSF_REGISTERED.txt first.")

    d, z = load()
    if a.real:
        print("\nREAL RESULT")
        for name, m in both(d, z).items():
            b, se = m["beta"], m["se"]
            print(f"{name}: worked={m['ok']} beta={b:.3f} se={se:.3f} OR={np.exp(b):.2f} "
                  f"95% CI OR [{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}] "
                  f"one-sided p={norm.sf(b / se):.4f}")
        return

    rng = np.random.default_rng(SEED)
    print(f"\nSAFE MODE, {a.runs} runs. This is NOT a result.")
    null, strict = [], []
    for i in range(a.runs):
        null.append(both(shuffle_investigator(d, rng), z))
        strict.append(both(invent_strict(d, rng), z))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{a.runs}", flush=True)
    summary(null, "Test 1. Investigator marks shuffled, no effect exists (beta near 0, false alarms around 5%)")
    app, found = pd.factorize(d["app"])[0], []
    for _ in range(10):
        inv = dev(shuffle_investigator(d, rng), "investigator")
        latent = .5 * inv + rng.normal(0, 1, app.max() + 1)[app] + rng.logistic(size=len(d))
        found.append(ordinal_mixed(np.digitize(latent, [-2, -1, 0, 1, 2]), inv[:, None], app)["beta"])
    print(f"\nTest 2. Invented marks with a planted effect of 0.5\n  mean beta found: {np.mean(found):.3f}")
    summary(strict, "Test 3. Invented strict reviewers, no halo (is the method fooled by strictness?)")


if __name__ == "__main__":
    main()
