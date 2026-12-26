"""H1, F1000Research: does the same reviewer credit Top-50 authors more for a revision?"""
import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.miscmodels.ordinal_model import OrderedModel

from h1_elife import OSF_FILE, SEED, controls, selection, shuffled

REVIEWS = "data/processed/nlpeer_reviews.csv"
PAPERS = "data/processed/f1000_final.csv"
VERDICTS = {"reject": 1, "approve-with-reservations": 2, "approve": 3}


def load():
    r = pd.read_csv(REVIEWS, low_memory=False)
    r = r[r["dataset"] == "F1000"].copy()
    r["verdict"] = r["scores.overall"].map(VERDICTS)
    r["v"] = r["version"].str.lstrip("v").astype(int)

    # one row per paper and reviewer, one column per version (lower verdict if there are two)
    wide = r.pivot_table(index=["paper_id", "reviewer_pid"], columns="v", values="verdict", aggfunc="min")
    print("reviewer rated 2+ versions: ", (wide.notna().sum(axis=1) >= 2).sum())
    pairs = wide[[1, 2]].dropna().rename(columns={1: "first", 2: "revised"}).reset_index()
    print("rated both v1 and v2:       ", len(pairs))

    p = pd.read_csv(PAPERS, low_memory=False).rename(columns={
        "top50_global": "top", "last_english": "eng", "primary_field": "subject"})
    p = p[["paper_id", "top", "eng", "subject", "year", "n_authors"]]
    by_paper = r.groupby("paper_id")
    p["was_revised"] = (p["paper_id"].map(by_paper["v"].max()) >= 2).astype(int)
    p["first"] = p["paper_id"].map(r[r["v"] == 1].groupby("paper_id")["verdict"].min())

    pairs = pairs.merge(p.drop(columns=["first", "was_revised"]), on="paper_id")
    print("+ found in the paper table: ", len(pairs))
    pairs = pairs.dropna().reset_index(drop=True)
    print("+ institution and country:  ", len(pairs), " <- used in the model")
    print("  papers:", pairs["paper_id"].nunique(), " reviewers:", pairs["reviewer_pid"].nunique())
    print("  first verdict (1 reject, 2 reservations, 3 approve):",
          pairs["first"].astype(int).value_counts().sort_index().to_dict())

    # a first verdict that always leads to the same second verdict carries no information
    varies = pairs.groupby("first")["revised"].transform("nunique") > 1
    if not varies.all():
        print("  dropped, second verdict never varies:", (~varies).sum())
    return p, pairs[varies].reset_index(drop=True)


def fit(y, groups, z, paper):
    """Equation 3.1; standard errors allow reviewers of one paper to agree."""
    x = pd.concat([groups.astype(float), z], axis=1)
    model = OrderedModel(pd.Series(pd.Categorical(y, ordered=True)), x, distr="logit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = model.fit(method="bfgs", maxiter=1000, disp=False)
        k = x.shape[1]
        est = np.asarray(r.params)
        naive = np.asarray(r.cov_params())
    # score of each row for the slopes and (transformed) thresholds
    score = np.asarray(model.score_obs(est))
    by_paper = pd.DataFrame(score).groupby(np.asarray(paper)).sum().to_numpy()
    g = len(by_paper)
    robust = naive @ (by_paper.T @ by_paper) @ naive * g / (g - 1)
    out = {"ok": bool(r.mle_retvals["converged"]) and np.isfinite(robust).all()}
    for i, name in enumerate(("top", "eng")):
        out[f"beta_{name}"] = est[i]
        out[f"se_{name}"] = np.sqrt(robust[i, i])
        out[f"naive_{name}"] = np.sqrt(naive[i, i])
    return out


def shuffle_papers(pairs, rng):
    """Shuffle whole papers, so all reviewers of a paper still share its group."""
    papers = pairs.drop_duplicates("paper_id").set_index("paper_id")[["top", "eng"]]
    return shuffled(papers, rng).loc[pairs["paper_id"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--runs", type=int, default=100)
    a = ap.parse_args()
    if a.real and not (OSF_FILE.exists() and "osf.io" in OSF_FILE.read_text()):
        sys.exit("STOP: put the link to the submitted OSF registration in OSF_REGISTERED.txt first.")

    rng = np.random.default_rng(SEED)
    papers, d = load()
    z = controls(d)

    if a.real:
        print("\nSelection check")
        selection(papers)
        m = fit(d["revised"], d[["top", "eng"]], z, d["paper_id"])
        print("\nREAL RESULT, converged:", m["ok"])
        for g in ("top", "eng"):
            b, se = m[f"beta_{g}"], m[f"se_{g}"]
            print(f"{g}: beta={b:.3f} se={se:.3f} OR={np.exp(b):.2f} "
                  f"95% CI OR [{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}] "
                  f"one-sided p={norm.sf(b / se):.4f}")
        return

    print(f"\nSAFE MODE: author groups are shuffled {a.runs} times. This is NOT a result.")
    print("\nTest 0. Selection check runs (shuffled groups)")
    selection(papers, np.random.default_rng(SEED + 1))
    print("\nFitting the models:")
    rows = []
    for i in range(a.runs):
        rows.append(fit(d["revised"], shuffle_papers(d, rng), z, d["paper_id"]))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{a.runs}", flush=True)
    t = pd.DataFrame(rows)
    ok = t[t["ok"]]
    print("\nTest 1. No effect exists")
    print(f"  models that converged:    {len(ok)}/{len(t)}   (should be all)")
    if len(ok):
        print(f"  mean beta:                {ok['beta_top'].mean():.3f}   (should be near 0)")
        print(f"  real spread of beta:      {ok['beta_top'].std():.3f}   (standard error should be close to this)")
        for label, se in (("papers taken into account", "se_top"), ("papers ignored", "naive_top")):
            false = (norm.sf(ok["beta_top"] / ok[se]) < .05).mean()
            other = (norm.cdf(ok["beta_top"] / ok[se]) < .05).mean()
            print(f"  {label}: standard error {ok[se].mean():.3f}, "
                  f"false alarms {false:.1%}, in the opposite direction {other:.1%}")

    first = z.filter(like="first_").to_numpy() @ np.arange(1, z.filter(like="first_").shape[1] + 1)
    found = []
    for _ in range(10):
        g = shuffle_papers(d, rng)
        latent = first + 0.5 * g["top"] + rng.logistic(size=len(d))
        y = pd.qcut(latent, [0, .1, .4, 1], labels=False)
        found.append(fit(y, g, z, d["paper_id"])["beta_top"])
    print("\nTest 2. Invented verdicts with a planted effect of 0.5")
    print(f"  mean beta found:          {np.mean(found):.3f}   (should be near 0.5)")


if __name__ == "__main__":
    main()