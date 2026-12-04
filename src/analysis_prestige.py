from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

PROC, RES = Path("data/processed"), Path("results")
RES.mkdir(exist_ok=True)
CSR = "https://raw.githubusercontent.com/emeryberger/CSrankings/gh-pages/"
AI_AREAS = {"nips", "icml", "aaai", "ijcai", "cvpr", "iccv", "eccv", "acl", "emnlp", "naacl", "kdd"}
TOP_N, WINDOW = 50, 3

SECOND_LEVEL = {"ac", "edu", "co", "com", "org", "gov", "net", "res"}


def base_domain(d):
    if not isinstance(d, str) or "." not in d:
        return None
    parts = d.lower().strip().strip(".").split(".")
    if len(parts) >= 3 and parts[-2] in SECOND_LEVEL and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


# prestige A: CSRankings

def csrankings_top(years):
    """{year: set of top domains}, plus the score table for inspection."""
    inst = pd.read_csv(CSR + "institutions.csv")
    inst["domain"] = inst.homepage.astype(str).str.split("//").str[-1].str.split("/").str[0].map(base_domain)
    pubs = pd.read_csv(CSR + "generated-author-info.csv")
    pubs = pubs[pubs.area.isin(AI_AREAS)]
    rows, top = [], {}
    for y in years:
        win = pubs[(pubs.year >= y - WINDOW) & (pubs.year <= y - 1)]
        score = win.groupby("dept").adjustedcount.sum().sort_values(ascending=False)
        top_inst = set(score.head(TOP_N).index)
        top[y] = set(inst.loc[inst.institution.isin(top_inst), "domain"].dropna())
        rows += [dict(year=y, institution=i, ai_score=round(s, 2), rank=r + 1)
                 for r, (i, s) in enumerate(score.head(100).items())]
    pd.DataFrame(rows).to_csv(RES / "csrankings_ai_scores.csv", index=False)
    return top


# prestige B: historical ICLR acceptances

def historical_top(df):
    top = {}
    acc = df[df.accepted].copy()
    acc_dom = pd.concat([acc[["year", "first_domain"]].rename(columns={"first_domain": "d"}),
                         acc[["year", "last_domain"]].rename(columns={"last_domain": "d"})]).dropna()
    for y in sorted(df.year.unique()):
        prev = acc_dom[acc_dom.year < y]
        top[y] = set(prev.d.value_counts().head(TOP_N).index) if len(prev) else None
    return top


def flag(df, top):
    def f(r):
        t = top.get(r.year)
        if t is None:
            return np.nan
        return float(r.first_domain in t or r.last_domain in t)
    return df.apply(f, axis=1)


# tests

def tests_by_year(df, col):
    out = []
    for y, d in df.dropna(subset=[col]).groupby("year"):
        a, b = d[d[col] == 1], d[d[col] == 0]
        if len(a) < 10 or len(b) < 10:
            continue
        u = stats.mannwhitneyu(a.mean_rating, b.mean_rating)
        r_rb = 2 * u.statistic / (len(a) * len(b)) - 1
        ct = pd.crosstab(d[col], d.accepted)
        chi2, p_chi, _, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / ct.values.sum())
        out.append(dict(measure=col, year=y, n_top=len(a), n_other=len(b),
                        rating_top=a.mean_rating.mean(), rating_other=b.mean_rating.mean(),
                        p_rating=u.pvalue, rank_biserial=r_rb,
                        accept_top=a.accepted.mean(), accept_other=b.accepted.mean(),
                        p_accept=p_chi, cramers_v=v))
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = pd.read_csv(PROC / "iclr_all.csv")
    df["accepted"] = df.accepted.astype(bool)
    df["withdrawn"] = df.withdrawn.astype(bool)
    df = df[(df.n_reviews > 0) & (~df.withdrawn)].copy()
    df["any_industry"] = df.any_industry.fillna(False).astype(bool)
    df["rating_z"] = df.groupby("year").mean_rating.transform(lambda s: (s - s.mean()) / s.std())
    df["log_authors"] = np.log1p(df.n_authors)

    print("=== sample per year (reviewed, not withdrawn) ===")
    print(df.groupby("year").agg(papers=("id", "size"), reviews=("n_reviews", "mean"),
                                 accept_rate=("accepted", "mean"), rating=("mean_rating", "mean")).round(2))

    years = sorted(df.year.unique())
    df["top_csr"] = flag(df, csrankings_top(years))
    df["top_hist"] = flag(df, historical_top(df))
    print("\nshare of 'top' papers per year:")
    print(df.groupby("year")[["top_csr", "top_hist"]].mean().round(2))

    res = pd.concat([tests_by_year(df, "top_csr"), tests_by_year(df, "top_hist")], ignore_index=True)
    pvals = np.r_[res.p_rating, res.p_accept]
    rej, p_holm, _, _ = multipletests(pvals, method="holm")
    res["p_rating_holm"], res["p_accept_holm"] = p_holm[:len(res)], p_holm[len(res):]
    res.round(4).to_csv(RES / "prestige_by_year.csv", index=False)
    print("\n=== per-year tests (Holm-corrected) ===")
    print(res[["measure", "year", "n_top", "rating_top", "rating_other", "rank_biserial", "p_rating_holm",
               "accept_top", "accept_other", "cramers_v", "p_accept_holm"]].round(3).to_string(index=False))

    with open(RES / "prestige_models.txt", "w") as f:
        for col in ["top_csr", "top_hist"]:
            d = df.dropna(subset=[col]).copy()
            d["top"] = d[col]
            if d.top.nunique() < 2:
                print(f"{col}: no variation in 'top', models skipped")
                continue
            models = []
            try:
                models.append(("OLS rating_z", smf.ols("rating_z ~ top + log_authors + any_industry + C(year)",
                                                       data=d).fit(cov_type="HC3")))
            except Exception as e:
                print(f"{col}: OLS failed ({type(e).__name__})")
            try:
                models.append(("Logit accepted (controls for rating)",
                               smf.logit("accepted ~ top + rating_z + C(year)",
                                         data=d.assign(accepted=d.accepted.astype(int))).fit(disp=0, maxiter=200)))
            except Exception as e:
                print(f"{col}: Logit failed ({type(e).__name__}: {str(e)[:80]})")
            for name, m in models:
                block = f"\n##### {col}: {name}\n{m.summary().tables[1]}\n"
                f.write(block)
                row = m.params.get("top"), m.pvalues.get("top")
                print(f"{col:9s} {name:38s} coef(top) = {row[0]:+.3f}  p = {row[1]:.4f}")
    print("\nsaved: results/prestige_by_year.csv, results/prestige_models.txt, results/csrankings_ai_scores.csv")
