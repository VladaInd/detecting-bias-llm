from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("data/raw/grants")
PROC = Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)


def add_deviations(df: pd.DataFrame, app_col: str, criteria: list[str]) -> pd.DataFrame:
    for c in criteria:
        df[c + "_dev"] = df[c] - df.groupby(app_col)[c].transform("mean")
    return df


def build_nih() -> pd.DataFrame:
    df = pd.read_csv(RAW / "nih" / "NIH-public-data_Erosheva-et-al.csv")
    print(f"NIH raw rows: {len(df):,}")

    # the public file repeats some reviews (matched samples) -> keep one per reviewer x application
    df = df.drop_duplicates(subset=["APPLICATION_ID", "REVIEWER_ID"])
    print(f"  after removing duplicate reviewer x application rows: {len(df):,}")

    n_rev = df.groupby("APPLICATION_ID")["REVIEWER_ID"].transform("count")
    df = df[n_rev >= 2].copy()
    print(f"  after removing applications with one review: {len(df):,} reviews, "
          f"{df.APPLICATION_ID.nunique():,} applications, {df.REVIEWER_ID.nunique():,} reviewers")

    crit = ["SIGNIFICANCE_INIT", "INVESTIGATOR_INIT", "INNOVATION_INIT",
            "APPROACH_INIT", "ENVIRONMENT_INIT", "IMPACT_INIT"]
    for c in crit:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["IMPACT_FINAL_NUM"] = pd.to_numeric(df["IMPACT_FINAL"], errors="coerce")   # 'ND' -> NaN
    df["discussed"] = df["IMPACT_FINAL"].astype(str).str.upper().ne("ND")
    df["top_tier"] = (df["INSTITUTION_BIN"] == 1).astype(int)   # CHECK in README: is bin 1 the most funded?

    df = add_deviations(df, "APPLICATION_ID", crit)

    # description only
    per_app = df.groupby("APPLICATION_ID")
    print("  reviews per application:", per_app.size().value_counts().sort_index().to_dict())
    print("  reviews per reviewer (max):", df.groupby("REVIEWER_ID").size().max())
    print(f"  discussed applications: {100 * per_app['discussed'].first().mean():.0f}%")
    print("  institution bin shares (% of applications):",
          (100 * per_app["INSTITUTION_BIN"].first().value_counts(normalize=True)).round(1).sort_index().to_dict())

    df.to_csv(PROC / "nih_reviews.csv", index=False)
    print("  saved", PROC / "nih_reviews.csv")
    return df


def build_aibs() -> pd.DataFrame:
    wide = pd.read_csv(RAW / "aibs" / "ReviewData.csv")
    wide = wide.loc[:, ~wide.columns.str.startswith("Unnamed")]
    print(f"\nAIBS applications: {len(wide)}")

    app_cols = {"Review Year": "year", "Anon PropID": "app_id", "ProType": "pro_type",
                "Anon Inv ID": "pi_id", "Org Type": "org_type",
                "PI Gender Coded (F=1, M=2)": "pi_gender",
                "PI Rank (3=Full, 1=Asst)": "pi_rank",
                "PI Deg Coded (PhD=1, MD=2, PhD/MD=3)": "pi_degree"}
    score_cols = {"Sci Merit": "sci_merit", "Inn": "innovation", "Appr": "approach",
                  "Inv": "investigator", "Sig": "significance", "Impact": "impact"}

    rows = []
    for r in "ABC":
        part = wide[list(app_cols)].rename(columns=app_cols)
        part["reviewer_slot"] = r
        for src, dst in score_cols.items():
            part[dst] = wide[f"{src} [{r}]"]
        part["reviewer_expertise"] = wide[f"RevExp[{r}]"]
        part["reviewer_id"] = wide[f"Anon RevID [{r}]"]
        part["rev_institution"] = wide[f"Rev{r} Instit Coded (1=Academia, 2-Govt)"]
        part["rev_gender"] = wide[f"Rev{r} Gender Coded (F=1, M=2)"]
        part["rev_rank"] = wide[f"Rev{r} Rank (3=Full, 1=Asst)"]
        part["rev_degree"] = wide[f"Rev{r} Deg Coded (PhD=1, MD=2, PhD/MD=3)"]
        rows.append(part)
    df = pd.concat(rows, ignore_index=True).dropna(subset=["reviewer_id"])

    crit = list(score_cols.values())
    df = add_deviations(df, "app_id", crit)

    print(f"  reviews: {len(df)}, reviewers: {df.reviewer_id.nunique()}, "
          f"reviews per reviewer (mean): {df.groupby('reviewer_id').size().mean():.1f}")
    print("  years:", sorted(df.year.unique()))
    print("  PI rank (applications):", wide["PI Rank (3=Full, 1=Asst)"].value_counts(dropna=False).to_dict())
    print("  org type (applications):", wide["Org Type"].value_counts(dropna=False).to_dict())

    df.to_csv(PROC / "aibs_reviews.csv", index=False)
    print("  saved", PROC / "aibs_reviews.csv")
    return df


if __name__ == "__main__":
    build_nih()
    build_aibs()
