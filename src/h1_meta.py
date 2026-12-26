"""H1, final step: combine eLife, F1000Research and SciPost into one answer."""
import argparse
import sys

import numpy as np
from scipy.stats import norm

import h1_elife
import h1_f1000
import h1_scipost
from h1_elife import OSF_FILE, SEED, controls


def load_elife(last_year=9999):
    d = h1_elife.load()
    d = d[(d["was_revised"] == 1) & (d["year"] <= last_year)]
    d = d.dropna(subset=["first", "revised", "top", "eng", "subject", "year", "n_authors"])
    return d.reset_index(drop=True)


def combine(beta, se):
    """Random-effects meta-analysis (DerSimonian and Laird)."""
    beta, var = np.asarray(beta), np.asarray(se) ** 2
    w = 1 / var
    q = (w * (beta - (w * beta).sum() / w.sum()) ** 2).sum()
    tau2 = max(0, (q - (len(beta) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (var + tau2)
    return (w * beta).sum() / w.sum(), np.sqrt(1 / w.sum()), tau2


def fit_elife(d, groups):
    m = h1_elife.fit(d["revised"], groups, controls(d))
    return m["beta_top"], m["se_top"], m["ok"]


def fit_clustered(d, groups):
    m = h1_f1000.fit(d["revised"], groups, controls(d), d["paper_id"])
    return m["beta_top"], m["se_top"], m["ok"]


def line(name, b, se):
    print(f"{name:22s} beta={b:6.3f}  OR={np.exp(b):.2f}  "
          f"95% CI [{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--runs", type=int, default=100)
    a = ap.parse_args()
    if a.real and not (OSF_FILE.exists() and "osf.io" in OSF_FILE.read_text()):
        sys.exit("STOP: put the link to the submitted OSF registration in OSF_REGISTERED.txt first.")

    print("--- F1000Research")
    f1000 = h1_f1000.load()[1]
    print("--- SciPost")
    scipost = h1_scipost.load()[1]
    print("--- eLife")
    elife = load_elife()
    print("used in the model:", len(elife))
    g = ["top", "eng"]

    if a.real:
        print("\nREAL RESULT, H1")
        parts = [fit_elife(elife, elife[g]), fit_clustered(f1000, f1000[g]), fit_clustered(scipost, scipost[g])]
        for name, (b, se, ok) in zip(("eLife", "F1000Research", "SciPost"), parts):
            line(name + ("" if ok else " (NOT converged)"), b, se)
        b, se, tau2 = combine([p[0] for p in parts], [p[1] for p in parts])
        line("TOGETHER", b, se)
        print(f"one-sided p={norm.sf(b / se):.4f} (before the Holm correction), tau2={tau2:.3f}")
        early = load_elife(2025)
        p = fit_elife(early, early[g])
        print("\nSensitivity check, eLife without 2026")
        line("eLife", p[0], p[1])
        b, se, _ = combine([p[0], parts[1][0], parts[2][0]], [p[1], parts[1][1], parts[2][1]])
        line("TOGETHER", b, se)
        return

    rng = np.random.default_rng(SEED)
    print(f"\nSAFE MODE, {a.runs} runs. This is NOT a result.")
    betas, ses, failed = [], [], 0
    for i in range(a.runs):
        parts = [fit_elife(elife, h1_elife.shuffled(elife[g], rng)),
                 fit_clustered(f1000, h1_f1000.shuffle_papers(f1000, rng)),
                 fit_clustered(scipost, h1_f1000.shuffle_papers(scipost, rng))]
        failed += not all(p[2] for p in parts)
        b, se, _ = combine([p[0] for p in parts], [p[1] for p in parts])
        betas.append(b)
        ses.append(se)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{a.runs}", flush=True)
    betas, ses = np.array(betas), np.array(ses)
    print("\nTest. No effect exists, three venues together")
    print(f"  runs with a problem: {failed}   (should be 0)")
    print(f"  mean beta:           {betas.mean():.3f}   (should be near 0)")
    print(f"  spread of beta:      {betas.std():.3f}")
    print(f"  standard error:      {ses.mean():.3f}   (should be close to the spread)")
    print(f"  false alarms:        {(norm.sf(betas / ses) < .05).mean():.0%}   (should be around 5%)")


if __name__ == "__main__":
    main()
