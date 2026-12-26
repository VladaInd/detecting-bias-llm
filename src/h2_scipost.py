"""H2, SciPost: does a lower grammar mark go together with a lower validity mark? """
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

DATA = Path("data/processed/scipost_reports.csv")
OSF_FILE = Path("OSF_REGISTERED.txt")
SEED = 2026
MIN_LEVEL = 20
MARKS = ["validity", "significance", "originality", "clarity", "grammar"]
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(15)
LOG_WEIGHTS = np.log(WEIGHTS / WEIGHTS.sum())


def load():
    r = pd.read_csv(DATA, low_memory=False)
    r = r[r["research_journal"] == 1]
    r = r[r["version"] == r.groupby("thread")["version"].transform("min")]
    r = r.dropna(subset=MARKS)
    r = r[r.groupby("thread")["thread"].transform("size") >= 2]
    return r[["thread", *MARKS]].reset_index(drop=True)


def deviation(d, mark):
    return (d[mark] - d.groupby("thread")[mark].transform("mean")).to_numpy()


def levels(y):
    """0, 1, 2...; levels with few reports join their neighbour."""
    y = pd.Series(np.asarray(y, dtype=float))
    while y.nunique() > 2:
        n = y.value_counts().sort_index()
        if n.min() >= MIN_LEVEL:
            break
        v = list(n.index)
        i = v.index(n.idxmin())
        y = y.replace(v[i], v[i + 1] if i == 0 else v[i - 1])
    return pd.Categorical(y, ordered=True).codes.astype(int)


def ordinal_mixed(y, x, paper):
    """Cumulative logit model with a random effect of the paper, errors clustered by paper."""
    k, m = x.shape[1], y.max()
    n_papers = paper.max() + 1

    def loss(par, by_paper=False):
        b, sd, t = par[:k], par[k], par[k + 1:]
        step = np.exp(t[1:])
        cuts = np.r_[-np.inf, t[0], t[0] + np.cumsum(step), np.inf]
        eta = (x @ b)[:, None] + sd * NODES
        hi, lo = expit(cuts[y + 1][:, None] - eta), expit(cuts[y][:, None] - eta)
        p = np.maximum(hi - lo, 1e-300)
        total = np.zeros((n_papers, len(NODES)))
        np.add.at(total, paper, np.log(p))
        total += LOG_WEIGHTS
        top = total.max(axis=1, keepdims=True)
        lik = np.exp(total - top)
        weight = (lik / lik.sum(axis=1, keepdims=True))[paper]
        value = -(top[:, 0] + np.log(lik.sum(axis=1))).sum()

        d_eta = weight * (hi + lo - 1)
        d_hi = (weight * hi * (1 - hi) / p).sum(axis=1)
        d_lo = (weight * lo * (1 - lo) / p).sum(axis=1)
        d_cut = (np.bincount(y, d_hi, m + 1)[:-1] - np.bincount(y, d_lo, m + 1)[1:])
        if by_paper:
            # derivative of every paper's likelihood, for standard errors clustered by paper
            cut_rows = np.column_stack([np.where(y == c, d_hi, 0) - np.where(y == c + 1, d_lo, 0) for c in range(m)])
            later = np.cumsum(cut_rows[:, ::-1], axis=1)[:, ::-1]
            rows = np.column_stack([x * d_eta.sum(axis=1)[:, None], (d_eta * NODES).sum(axis=1),
                                    later[:, :1], later[:, 1:] * step])
            out = np.zeros((n_papers, rows.shape[1]))
            np.add.at(out, paper, rows)
            return out
        after = np.cumsum(d_cut[::-1])[::-1]
        grad = np.r_[x.T @ d_eta.sum(axis=1), (d_eta * NODES).sum(), after[0], after[1:] * step]
        return value, -grad

    share = np.cumsum(np.bincount(y, minlength=m + 1))[:-1] / len(y)
    cut = np.log(share / (1 - share))
    start = np.r_[np.zeros(k), 0.5, cut[0], np.log(np.diff(cut))]
    r = minimize(loss, start, jac=True, method="BFGS", options={"gtol": 1e-3, "maxiter": 500})
    h = 1e-4
    hess = np.array([(loss(r.x + h * e)[1] - loss(r.x - h * e)[1]) / (2 * h) for e in np.eye(len(start))])
    inverse, score = np.linalg.pinv((hess + hess.T) / 2), loss(r.x, by_paper=True)
    se = np.sqrt(np.diag(inverse @ (score.T @ score) @ inverse * n_papers / (n_papers - 1)))
    ok = np.abs(loss(r.x)[1]).max() < 0.1 and np.isfinite(se[0]) and se[0] > 0
    return {"beta": r.x[0], "se": se[0], "ok": bool(ok)}


def both(d):
    paper = pd.factorize(d["thread"])[0]
    x = np.column_stack([deviation(d, "grammar"), deviation(d, "clarity")])
    return {"validity minus originality": ordinal_mixed(levels(d["validity"] - d["originality"]), x, paper),
            "validity alone": ordinal_mixed(levels(d["validity"]), x, paper)}


def shuffle_grammar(d, rng):
    """Mix the grammar marks among the referees of the same paper."""
    order = np.lexsort((rng.random(len(d)), pd.factorize(d["thread"])[0]))
    place = np.argsort(pd.factorize(d["thread"])[0], kind="stable")
    g = d["grammar"].to_numpy()
    mixed = g.copy()
    mixed[place] = g[order]
    return d.assign(grammar=mixed)


def invent_strict(d, rng):
    """Invented marks: referees differ in strictness, but there is no halo at all."""
    paper = pd.factorize(d["thread"])[0]
    quality, strict = rng.normal(0, .5, paper.max() + 1)[paper], rng.normal(0, .5, len(d))
    out = d[["thread"]].copy()
    for mark, mean, best in (("validity", 4.88, 6), ("originality", 4.45, 6),
                             ("clarity", 4.60, 6), ("grammar", 5.86, 7)):
        own = rng.normal(0, .5, paper.max() + 1)[paper]
        out[mark] = np.clip(np.round(mean + quality + own - strict + rng.normal(0, .6, len(d))), 1, best)
    return out


def summary(rows, title):
    print(f"\n{title}")
    for name in rows[0]:
        t = pd.DataFrame([r[name] for r in rows])
        ok = t[t["ok"]]
        print(f"  {name}: worked {len(ok)}/{len(t)}, mean beta {ok['beta'].mean():.3f}, "
              f"spread {ok['beta'].std():.3f}, standard error {ok['se'].mean():.3f}, "
              f"false alarms {(norm.sf(ok['beta'] / ok['se']) < .05).mean():.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    if a.real and not (OSF_FILE.exists() and "osf.io" in OSF_FILE.read_text()):
        sys.exit("STOP: put the link to the submitted OSF registration in OSF_REGISTERED.txt first.")

    d = load()
    print("reports used:", len(d), " papers:", d["thread"].nunique())
    print("papers where referees disagree on grammar:", (d.groupby("thread")["grammar"].nunique() > 1).sum())

    if a.real:
        print("\nREAL RESULT")
        for name, m in both(d).items():
            b, se = m["beta"], m["se"]
            print(f"{name}: worked={m['ok']} beta={b:.3f} se={se:.3f} OR={np.exp(b):.2f} "
                  f"95% CI OR [{np.exp(b - 1.96 * se):.2f}, {np.exp(b + 1.96 * se):.2f}] "
                  f"one-sided p={norm.sf(b / se):.4f}")
        return

    rng = np.random.default_rng(SEED)
    print(f"\nSAFE MODE, {a.runs} runs. This is NOT a result.")
    null, strict = [], []
    for i in range(a.runs):
        null.append(both(shuffle_grammar(d, rng)))
        strict.append(both(invent_strict(d, rng)))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{a.runs}", flush=True)
    summary(null, "Test 1. Grammar shuffled, no effect exists (beta near 0, false alarms around 5%)")

    paper, found = pd.factorize(d["thread"])[0], []
    for _ in range(20):
        s = shuffle_grammar(d, rng)
        x = np.column_stack([deviation(s, "grammar"), deviation(s, "clarity")])
        latent = .5 * x[:, 0] + .5 * x[:, 1] + rng.normal(0, 1, paper.max() + 1)[paper] + rng.logistic(size=len(s))
        found.append(ordinal_mixed(np.digitize(latent, [-3, -1.5, 0, 2]), x, paper)["beta"])
    print(f"\nTest 2. Invented marks with a planted effect of 0.5\n  mean beta found: {np.mean(found):.3f}")
    summary(strict, "Test 3. Invented strict referees, no halo (which outcome is fooled by strictness?)")


if __name__ == "__main__":
    main()