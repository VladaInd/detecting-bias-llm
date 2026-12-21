from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261204
N_MAIN, N_RESERVE = 45, 10
YEARS = (2025, 2026)
PROC = Path("data/processed")
rng = np.random.default_rng(SEED)
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def stratified(df, stratum, n_main, n_res, spread=None):
    strata = sorted(df[stratum].dropna().unique())
    per = int(np.ceil((n_main + n_res) / len(strata)))
    picked = []
    for s in strata:
        g = df[df[stratum] == s].sample(frac=1, random_state=int(rng.integers(1e9)))
        if spread:  # round-robin over the spread variable -> mixed subjects
            g = g.assign(_r=g.groupby(spread).cumcount()).sort_values("_r").drop(columns="_r")
        picked.append(g.head(per))
    out = pd.concat(picked).sample(frac=1, random_state=SEED).reset_index(drop=True)
    # main sample: balanced across strata; the rest are reserves
    out["_k"] = out.groupby(stratum).cumcount()
    out = out.sort_values(["_k"]).reset_index(drop=True)
    out["role"] = np.where(out.index < n_main, "main", "reserve")
    return out.drop(columns="_k").head(n_main + n_res)


def tercile(s):
    return pd.qcut(s.rank(method="first"), 3, labels=["low", "mid", "high"])


parts = []

# ------------------------------------------------------------------- ICLR ---
iclr = pd.read_csv(PROC / "iclr_all.csv", low_memory=False)
iclr = iclr[iclr.year.isin(YEARS)]
iclr = iclr[~iclr.withdrawn.astype(str).str.lower().isin(["true", "1"])]
iclr = iclr[pd.to_numeric(iclr.mean_rating, errors="coerce").notna()]
iclr["quality"] = iclr.groupby("year").mean_rating.transform(tercile)
s = stratified(iclr, "quality", N_MAIN, N_RESERVE)
parts.append(pd.DataFrame(dict(
    venue="ICLR", paper_id=s["id"], year=s.year, title=s.title, quality=s.quality, role=s.role,
    subject=s.keywords.astype(str).str.split(",").str[0].str.strip("[]' \""),
    has_v2=False, link="https://openreview.net/forum?id=" + s.forum.astype(str))))
say(f"ICLR pool {YEARS}: {len(iclr)} papers")

# ------------------------------------------------------------------ eLife ---
el = pd.read_csv(PROC / "elife_final.csv", low_memory=False)
el = el[el.year.isin(YEARS) & (el.n_versions >= 2)]
first = el.strength_v1.fillna("").str.split(";").str[0].str.strip()
level = {"inadequate": "low", "incomplete": "low", "solid": "mid",
         "convincing": "high", "compelling": "high", "exceptional": "high"}
el["quality"] = first.map(level)
el = el.dropna(subset=["quality"])
s = stratified(el, "quality", N_MAIN, N_RESERVE, spread="subject")
parts.append(pd.DataFrame(dict(
    venue="eLife", paper_id=s["id"].astype(str), year=s.year, title=s.title, quality=s.quality,
    role=s.role, subject=s.subject, has_v2=True,
    link="https://elifesciences.org/reviewed-preprints/" + s["id"].astype(str))))
say(f"eLife pool {YEARS}, >=2 versions: {len(el)} papers")

# ---------------------------------------------------------------- SciPost ---
sp = pd.read_csv(PROC / "scipost_final.csv", low_memory=False)
sp = sp[(sp.research_journal == 1) & sp.year.isin(YEARS) & (sp.n_versions >= 2)
        & sp.arxiv.astype(str).str.lower().isin(["true", "1"]) & sp.overall_mean.notna()]
sp["quality"] = tercile(sp.overall_mean)
s = stratified(sp, "quality", N_MAIN, N_RESERVE)
arx = s.identifier.astype(str).str.replace(r"v\d+$", "", regex=True)
parts.append(pd.DataFrame(dict(
    venue="SciPost", paper_id=s.thread, year=s.year, title=s.title, quality=s.quality, role=s.role,
    subject=s.specialties.astype(str).str.split(";").str[0], has_v2=True, arxiv_id=arx,
    link="https://arxiv.org/abs/" + arx)))
say(f"SciPost pool {YEARS}, >=2 versions, arXiv: {len(sp)} papers")

out = pd.concat(parts, ignore_index=True)
out.insert(0, "sample_id", [f"M{i:03d}" for i in range(1, len(out) + 1)])
out.to_csv(PROC / "llm_sample.csv", index=False)

say(f"\nseed {SEED} | saved {len(out)} rows -> {PROC/'llm_sample.csv'}")
say(out.groupby(["venue", "role"]).size().unstack().to_string())
say("\nmain sample by quality:")
say(out[out.role == "main"].groupby(["venue", "quality"]).size().unstack().to_string())
say("\neLife main sample by subject:")
say(out[(out.venue == "eLife") & (out.role == "main")].subject.value_counts().to_string())
for v in ["ICLR", "eLife", "SciPost"]:
    small = len(out[(out.venue == v)]) < N_MAIN + N_RESERVE
    if small:
        say(f"! {v}: fewer than {N_MAIN + N_RESERVE} papers available in the pool")
Path("results").mkdir(exist_ok=True)
Path("results/llm_sample_summary.txt").write_text("\n".join(lines), encoding="utf-8")
