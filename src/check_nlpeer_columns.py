from pathlib import Path

import pandas as pd

rev = pd.read_csv("data/processed/nlpeer_reviews.csv", low_memory=False)
pap = pd.read_csv("data/processed/nlpeer_papers.csv", low_memory=False)
KEYS = ("author", "affil", "institut", "country", "subject", "keyword", "doi",
        "date", "title", "venue", "track", "area", "decision", "accept", "license")

lines = []
for ds in sorted(rev.dataset.unique()):
    r = rev[rev.dataset == ds]
    p = pap[pap.dataset == ds]
    lines.append("=" * 70)
    lines.append(f"{ds}: {len(r)} reviews, {p.paper_id.nunique()} papers")
    lines.append("REVIEW columns (non-empty share, example):")
    for c in r.columns:
        share = r[c].notna().mean()
        if share > 0:
            ex = str(r[c].dropna().iloc[0])[:60]
            lines.append(f"   {c:50s} {share:5.0%}  {ex}")
    lines.append("PAPER columns about authors / topic / decision (non-empty share, example):")
    for c in p.columns:
        if any(k in c.lower() for k in KEYS):
            share = p[c].notna().mean()
            if share > 0:
                ex = str(p[c].dropna().iloc[0])[:60]
                lines.append(f"   {c:50s} {share:5.0%}  {ex}")
    multi = r.groupby(["paper_id", "version"]).size()
    lines.append(f"paper-versions with >=2 reviews: {(multi >= 2).sum()}")

text = "\n".join(lines)
print(text)
Path("results").mkdir(exist_ok=True)
Path("results/nlpeer_columns.txt").write_text(text, encoding="utf-8")
print("\nsaved: results/nlpeer_columns.txt")
