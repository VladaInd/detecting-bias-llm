"""H5 on the small AIBS data: is the direction the same as at NIH?"""
import argparse
import sys

import numpy as np
import pandas as pd

from h2_scipost import OSF_FILE, SEED, levels, ordinal_mixed, summary
from h5_nih import dev, shuffle_investigator

DATA = "data/processed/aibs_reviews.csv"
MARKS = ["investigator", "approach", "significance", "innovation"]


def load():
    d = pd.read_csv(DATA).rename(columns={"app_id": "app"})
    print("reviews:", len(d), " applications:", d["app"].nunique(), " reviewers:", d["reviewer_id"].nunique())
    d = d.dropna(subset=MARKS)
    d = d[d.groupby("app")["app"].transform("size") >= 2].reset_index(drop=True)
    print("with all four marks:", len(d), " applications:", d["app"].nunique(), " <- used in the model")
    print("applications where reviewers disagree on the investigator:",
          (d.groupby("app")["investigator"].nunique() > 1).sum())
    gender = (d["pi_gender"] == 1).astype(float).to_numpy()[:, None]
    return d[["app", *MARKS]], gender - gender.mean()


def both(d, gender):
    app = pd.factorize(d["app"])[0]
    inv = dev(d, "investigator")
    others = np.column_stack([dev(d, "significance"), dev(d, "innovation")])
    return {"approach minus significance":
                ordinal_mixed(levels((d["approach"] - d["significance"]).round(2)),
                              np.column_stack([inv, gender]), app),
            "approach, other marks controlled":
                ordinal_mixed(levels(d["approach"]), np.column_stack([inv, others, gender]), app)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--runs", type=int, default=300)
    a = ap.parse_args()
    if a.real and not (OSF_FILE.exists() and "osf.io" in OSF_FILE.read_text()):
        sys.exit("STOP: put the link to the submitted OSF registration in OSF_REGISTERED.txt first.")

    d, gender = load()
    if a.real:
        print("\nREAL RESULT (direction only)")
        for name, m in both(d, gender).items():
            b, se = m["beta"], m["se"]
            print(f"{name}: worked={m['ok']} beta={b:.3f} se={se:.3f} OR={np.exp(b):.2f} "
                  f"95% CI OR [{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}]")
        return

    rng = np.random.default_rng(SEED)
    print(f"\nSAFE MODE, {a.runs} runs. This is NOT a result.")
    summary([both(shuffle_investigator(d, rng), gender) for _ in range(a.runs)],
            "Test 1. Investigator marks shuffled, no effect exists (beta near 0, false alarms around 5%)")


if __name__ == "__main__":
    main()
