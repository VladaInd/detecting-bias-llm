"""H1, eLife: do Top-50 manuscripts gain more from revision?"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency, norm
from statsmodels.miscmodels.ordinal_model import OrderedModel

DATA = Path("data/processed/elife_final.csv")
OSF_FILE = Path("OSF_REGISTERED.txt")
SEED = 2026
MIN_SUBJECT = 30
MIN_FIRST = 20
MIN_YEAR = 30


def load():
    d = pd.read_csv(DATA, low_memory=False)
    # last_english is filled even where the country is unknown
    d.loc[d["last_country"].isna(), "last_english"] = np.nan
    d = d.rename(columns={"top50_global": "top", "last_english": "eng",
                          "str_v1_min": "first", "str_cur_min": "revised"})
    d["was_revised"] = (d["n_versions"] >= 2).astype(int)
    return d


def merge_rare(s, minimum):
    """Join ordered categories (first assessment, year) with few papers to their neighbour."""
    s = s.copy()
    while s.nunique() > 2:
        n = s.value_counts().sort_index()
        if n.min() >= minimum:
            break
        levels = list(n.index)
        i = levels.index(n.idxmin())
        s = s.replace(levels[i], levels[i + 1] if i == 0 else levels[i - 1])
    return s


def merge_subjects(s):
    """Small subjects become "Other"; if "Other" is still small, the next smallest joins it."""
    n = s.value_counts().sort_values()
    other = list(n[n < MIN_SUBJECT].index)
    if other and n[other].sum() < MIN_SUBJECT:
        other.append(n.index[len(other)])
    return s.where(~s.isin(other), "Other")


def controls(d):
    authors = np.log(d["n_authors"].clip(lower=1))
    parts = [
        pd.get_dummies(merge_rare(d["first"], MIN_FIRST), prefix="first", drop_first=True),
        pd.get_dummies(merge_subjects(d["subject"]), prefix="subj", drop_first=True),
        pd.get_dummies(merge_rare(d["year"], MIN_YEAR), prefix="year", drop_first=True),
        ((authors - authors.mean()) / authors.std()).rename("log_authors"),
    ]
    return pd.concat(parts, axis=1).astype(float)


def fit(y, groups, z):
    x = pd.concat([groups.astype(float), z], axis=1).reset_index(drop=True)
    y = pd.Series(pd.Categorical(y, ordered=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = OrderedModel(y, x, distr="logit").fit(method="bfgs", maxiter=1000, disp=False)
    return {"beta_top": r.params["top"], "se_top": r.bse["top"],
            "beta_eng": r.params["eng"], "se_eng": r.bse["eng"],
            "ok": bool(r.mle_retvals["converged"]) and np.isfinite(r.bse["top"])}


def selection(d, rng=None):
    """Do the author groups revise their papers equally often? (Section 3.3.2, Selection)"""
    d = d.dropna(subset=["first", "top", "eng", "subject", "year", "n_authors"])
    groups = d[["top", "eng"]] if rng is None else shuffled(d[["top", "eng"]], rng)
    differs = False
    for g in ("top", "eng"):
        table = pd.crosstab(groups[g], d["was_revised"])
        share = table[1] / table.sum(axis=1)
        p = chi2_contingency(table)[1]
        differs = differs or p < .05
        print(f"  {g}: revised {share.loc[0]:.1%} (no) vs {share.loc[1]:.1%} (yes), p={p:.3f}")
    if differs or rng is not None:
        x = sm.add_constant(pd.concat([groups, controls(d)], axis=1).astype(float))
        m = sm.Logit(d["was_revised"], x).fit(disp=False, maxiter=200)
        print("  logistic model converged:", m.mle_retvals["converged"])
        print("  logistic model of being revised:", ", ".join(
            f"{g} OR={np.exp(m.params[g]):.2f} p={m.pvalues[g]:.3f}" for g in ("top", "eng")))


def shuffled(groups, rng):
    return groups.iloc[rng.permutation(len(groups))].set_axis(groups.index)


def simulate(z, groups, effect, rng):
    """Invented revised assessments with a known Top-50 effect."""
    first = z.filter(like="first_")
    latent = (first * np.arange(1, first.shape[1] + 1)).sum(axis=1)
    latent = latent + effect * groups["top"] + rng.logistic(size=len(z))
    return pd.qcut(latent, [0, .05, .3, .6, .9, 1], labels=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--runs", type=int, default=100)
    a = ap.parse_args()
    if a.real and not (OSF_FILE.exists() and "osf.io" in OSF_FILE.read_text()):
        sys.exit("STOP: put the link to the submitted OSF registration in OSF_REGISTERED.txt first.")

    rng = np.random.default_rng(SEED)
    d = load()
    print("all manuscripts:           ", len(d))
    r = d[d["was_revised"] == 1]
    print("revised (2+ versions):     ", len(r), f" = {len(r) / len(d):.0%}")
    r = r.dropna(subset=["first", "revised"])
    print("+ both strength terms:     ", len(r))
    r = r.dropna(subset=["top", "eng", "subject", "year", "n_authors"])
    print("+ institution and country: ", len(r), " <- used in the model")
    groups, z = r[["top", "eng"]], controls(r)

    if a.real:
        print("\nSelection check")
        selection(d)
        m = fit(r["revised"], groups, z)
        print("\nREAL RESULT, converged:", m["ok"])
        for g in ("top", "eng"):
            b, se = m[f"beta_{g}"], m[f"se_{g}"]
            print(f"{g}: beta={b:.3f} se={se:.3f} OR={np.exp(b):.2f} "
                  f"95% CI OR [{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}] "
                  f"one-sided p={norm.sf(b / se):.4f}")
        return

    print(f"\nSAFE MODE: author groups are shuffled {a.runs} times. This is NOT a result.")
    print("\nTest 0. Selection check runs (shuffled groups)")
    selection(d, np.random.default_rng(SEED + 1))
    print("\nFitting the models:")
    rows = []
    for i in range(a.runs):
        rows.append(fit(r["revised"], shuffled(groups, rng), z))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{a.runs}", flush=True)
    t = pd.DataFrame(rows)
    ok = t[t["ok"]]
    print("\nTest 1. No effect exists")
    print(f"  models that converged:    {len(ok)}/{len(t)}   (should be all)")
    if len(ok):
        p = norm.sf(ok["beta_top"] / ok["se_top"])
        print(f"  mean beta:                {ok['beta_top'].mean():.3f}   (should be near 0)")
        print(f"  false alarms (p < 0.05):  {(p < .05).mean():.0%}   (should be around 5%)")
        print(f"  typical standard error:   {ok['se_top'].mean():.3f}")

    g = shuffled(groups, rng)
    s = [fit(simulate(z, g, 0.5, rng), g, z)["beta_top"] for _ in range(10)]
    print("\nTest 2. Invented assessments with a planted effect of 0.5")
    print(f"  mean beta found:          {np.mean(s):.3f}   (should be near 0.5)")


if __name__ == "__main__":
    main()