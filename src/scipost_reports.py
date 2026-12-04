import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW_FILE = Path("data/raw/scipost/submissions.jsonl")
OUT = Path("data/processed/scipost_reports.csv")
CORE = ["validity", "significance", "originality", "clarity"]
CORE_SCALE = {"poor": 1, "low": 2, "ok": 3, "good": 4, "high": 5, "top": 6}
LANG = ["formatting", "grammar"]
# CHECK: order taken from the SciPost report form; 'mediocre' assumed lowest
LANG_SCALE = {"mediocre": 1, "below threshold": 2, "acceptable": 3, "reasonable": 4,
              "good": 5, "excellent": 6, "perfect": 7}
RESEARCH_JOURNALS = {"SciPost Physics", "SciPost Physics Core"}


def name_of(x):
    if isinstance(x, dict):
        return x.get("name") or x.get("label") or x.get("slug")
    return None if x is None else str(x)


def version_nr(ident):
    m = re.search(r"v(\d+)$", str(ident or ""))
    return int(m.group(1)) if m else 1


def build():
    rows, raw_values = [], {c: Counter() for c in CORE + LANG}
    for line in RAW_FILE.open(encoding="utf-8"):
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        ident = (s.get("preprint") or {}).get("identifier_w_vn_nr") or s.get("identifier")
        for r in s.get("reports") or []:
            if r.get("status") not in (None, "vetted") or r.get("report_type") not in (None, "report_normal"):
                continue
            row = dict(thread=s.get("thread_hash"), identifier=ident, version=version_nr(ident),
                       journal=name_of(s.get("submitted_to")),
                       year=int(str(s.get("original_submission_date") or s.get("submission_date") or "0")[:4] or 0),
                       report_nr=r.get("report_nr"), invited=r.get("invited"),
                       date_submitted=r.get("date_submitted"))
            for c in CORE:
                v = str(r.get(c)).strip().lower()
                raw_values[c][v] += 1
                row[c] = CORE_SCALE.get(v)
            for c in LANG:
                v = str(r.get(c)).strip().lower()
                raw_values[c][v] += 1
                row[c] = LANG_SCALE.get(v)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["research_journal"] = df.journal.isin(RESEARCH_JOURNALS).astype(int)
    df.to_csv(OUT, index=False)

    r = df[df.research_journal == 1]
    lines = [f"SciPost reports -> {OUT}: {len(df)} reports (research journals: {len(r)})", ""]
    lines.append("raw values seen (all reports):")
    for c, cnt in raw_values.items():
        lines.append(f"   {c:13s} {dict(cnt.most_common(10))}")
    lines.append("")
    lines.append("share of reports with a numeric rating (research journals):")
    for c in CORE + LANG:
        lines.append(f"   {c:13s} {r[c].notna().mean():.3f}")
    full = r[CORE + ["grammar"]].notna().all(axis=1)
    lines.append(f"reports with ALL of validity/significance/originality/clarity/grammar: {full.sum()}")

    # RQ1: papers (first version) with >= 2 fully rated reports -> within-paper comparison
    first_v = r.groupby("thread").version.transform("min") == r.version
    per = r[first_v & full].groupby("thread").size()
    lines.append(f"RQ1 within-paper: first versions with >=2 fully rated reports: {(per >= 2).sum()} papers, "
                 f"{per[per >= 2].sum()} reports")

    # RQ2: threads with rated reports at v1 AND a later version
    rated = r[r[CORE].notna().any(axis=1)]
    vers = rated.groupby("thread").version.agg(["min", "max", "nunique"])
    multi = vers[vers["nunique"] >= 2]
    lines.append(f"RQ2: threads with rated reports in >=2 versions: {len(multi)}")
    lines.append(f"   number of rated versions per such thread: {multi['nunique'].value_counts().sort_index().to_dict()}")
    if len(multi):
        sub = rated[rated.thread.isin(multi.index)]
        lines.append(f"   reports per version (mean) in these threads: "
                     f"{sub.groupby(['thread','version']).size().groupby(level=1).mean().round(2).to_dict()}")
        # do report numbers repeat across versions? (hint whether report_nr is per referee)
        same_nr = sub.groupby(["thread", "report_nr"]).version.nunique()
        lines.append(f"   (thread, report_nr) pairs appearing in >1 version: {(same_nr > 1).mean():.3f}"
                     f"  -> report_nr is a counter, NOT a referee id, unless this is high")
    lines.append("")
    lines.append("Referee identity: NOT in our raw file (removed on purpose at download).")
    lines.append("Run 'probe' to see whether the API offers a referee id that could be hashed.")
    lines.append("Without it, RQ2 on SciPost compares v1 vs v2 at the paper level (mean of reports).")
    text = "\n".join(lines)
    print(text)
    Path("results").mkdir(exist_ok=True)
    Path("results/scipost_reports_summary.txt").write_text(text, encoding="utf-8")
    print("\nsaved: results/scipost_reports_summary.txt")


def probe():
    data = requests.get("https://scipost.org/api/submissions/", timeout=60,
                        headers={"User-Agent": "VSE master thesis", "Accept": "application/json"}).json()
    keys, author_kinds, n = Counter(), Counter(), 0
    for s in data.get("results", []):
        for r in s.get("reports") or []:
            n += 1
            keys.update(r.keys())
            a = r.get("author")
            if a is None:
                author_kinds["author missing/None"] += 1
            elif isinstance(a, dict):
                author_kinds["author dict with keys: " + ",".join(sorted(a.keys()))] += 1
            else:
                author_kinds[f"author {type(a).__name__}"] += 1
            if "anonymous" in r:
                author_kinds[f"anonymous={r.get('anonymous')}"] += 1
    print(f"reports on first API page: {n}")
    print("fields of a report:", dict(keys))
    print("referee field (no names shown):", dict(author_kinds))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"build": build, "probe": probe}.get(cmd, lambda: sys.exit(__doc__))()
