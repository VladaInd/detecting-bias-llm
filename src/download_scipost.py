import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://scipost.org/api/submissions/"
RAW, PROC = Path("data/raw/scipost"), Path("data/processed")
RAW_FILE = RAW / "submissions.jsonl"
HEAD = {"User-Agent": "VSE master thesis (research on peer review)", "Accept": "application/json"}

CORE = ["validity", "significance", "originality", "clarity"]
CORE_SCALE = {"poor": 1, "low": 2, "ok": 3, "good": 4, "high": 5, "top": 6}
LANG = ["formatting", "grammar"]
REPORT_KEEP = ["status", "report_type", "report_nr", "invited", "date_submitted",
               *CORE, *LANG]                      # no author, no texts


def get(url, **params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, headers=HEAD, timeout=60)
            if r.status_code == 200:
                return r.json()
            print(f"  {r.status_code} on {r.url}, retry {attempt + 1}")
        except (requests.RequestException, ValueError) as e:
            print(f"  {type(e).__name__}, retry {attempt + 1}")
        time.sleep(5 * (attempt + 1))
    return None


def slim(sub):
    sub = dict(sub)
    sub["reports"] = [{k: r.get(k) for k in REPORT_KEEP} for r in sub.get("reports") or []]
    sub.pop("comments", None)
    return sub


# download
def download():
    RAW.mkdir(parents=True, exist_ok=True)
    url, params, n, page = API, {}, 0, 1
    with RAW_FILE.open("w", encoding="utf-8") as f:
        while url:
            data = get(url, **params)
            if data is None:
                sys.exit(f"stopped at page {page}; run again (the file is rewritten from the start)")
            for s in data.get("results", []):
                f.write(json.dumps(slim(s), ensure_ascii=False) + "\n")
                n += 1
            if page % 20 == 0:
                print(f"page {page}: {n} / {data.get('count')}")
            url, params, page = data.get("next"), {}, page + 1
            time.sleep(0.3)
    print(f"saved {n} submission versions -> {RAW_FILE}")


#build
def name_of(x):
    if isinstance(x, dict):
        return x.get("name") or x.get("label") or x.get("slug") or json.dumps(x)[:40]
    return None if x is None else str(x)


def names(x):
    if isinstance(x, list):
        return [name_of(v) for v in x if v is not None]
    return [name_of(x)] if x else []


def version_nr(ident):
    m = re.search(r"v(\d+)$", str(ident or ""))
    return int(m.group(1)) if m else 1


def n_authors(author_list):
    parts = re.split(r",| and ", str(author_list or ""))
    return len([p for p in parts if p.strip()])


def build():
    PROC.mkdir(parents=True, exist_ok=True)
    rows, lang_values = [], {k: set() for k in LANG}
    for line in RAW_FILE.open(encoding="utf-8"):
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        ident = (s.get("preprint") or {}).get("identifier_w_vn_nr") or s.get("identifier")
        reps = [r for r in s.get("reports") or []
                if r.get("status") in (None, "vetted") and r.get("report_type") in (None, "report_normal")]
        row = dict(
            thread=s.get("thread_hash"), identifier=ident, version=version_nr(ident),
            arxiv=bool(re.match(r"^\d{4}\.\d{4,5}", str(ident or ""))),
            journal=name_of(s.get("submitted_to")), acad_field=name_of(s.get("acad_field")),
            specialties="; ".join(names(s.get("specialties"))), n_specialties=len(names(s.get("specialties"))),
            submission_date=s.get("submission_date"),
            year=int(str(s.get("original_submission_date") or s.get("submission_date") or "0")[:4] or 0),
            status=s.get("status"), n_authors=n_authors(s.get("author_list")),
            author_list=s.get("author_list"), title=s.get("title"),
            published=bool(s.get("publications")), n_reports=len(reps),
            n_invited=sum(bool(r.get("invited")) for r in reps),
        )
        for c in CORE:
            vals = [CORE_SCALE.get(str(r.get(c)).lower()) for r in reps]
            vals = [v for v in vals if v is not None]
            row[f"{c}_mean"] = np.mean(vals) if vals else np.nan
            row[f"{c}_min"] = min(vals) if vals else np.nan
        for c in LANG:
            vals = [str(r.get(c)).lower() for r in reps if r.get(c)]
            lang_values[c].update(vals)
            row[f"{c}_values"] = "; ".join(vals)
        core = [row[f"{c}_mean"] for c in CORE if not np.isnan(row[f"{c}_mean"])]
        row["overall_mean"] = np.mean(core) if core else np.nan
        rows.append(row)

    v = pd.DataFrame(rows)
    v.to_csv(PROC / "scipost_versions.csv", index=False)

    # one row per thread: ratings of the first reviewed version + final outcome
    v = v.sort_values(["thread", "version"])
    reviewed = v[v.n_reports > 0]
    first = reviewed.groupby("thread").head(1).set_index("thread")
    thr = v.groupby("thread").agg(n_versions=("version", "max"), accepted=("published", "any"),
                                  final_status=("status", "last"))
    t = first.join(thr).reset_index()
    t.to_csv(PROC / "scipost_all.csv", index=False)

    print(f"versions: {len(v)} | threads: {v.thread.nunique()} | threads with >=1 reviewed version: {len(t)}")
    print("status of versions:", v.status.value_counts().to_dict())
    print("final status of threads:", t.final_status.value_counts().head(10).to_dict())
    print("accepted share (threads with reports):", round(t.accepted.mean(), 3))
    print("journals:", t.journal.value_counts().head(8).to_dict())
    print("fields:", t.acad_field.value_counts().head(8).to_dict())
    print("per year:", t.year.value_counts().sort_index().to_dict())
    print("reports per first version:", t.n_reports.describe().round(2).to_dict())
    print("arXiv preprints:", round(t.arxiv.mean(), 3))
    for c in CORE:
        print(f"{c} mean (1=poor..6=top):", round(t[f'{c}_mean'].mean(), 2))
    print("values seen for formatting/grammar:", {k: sorted(x) for k, x in lang_values.items()})
    print("\nsaved: data/processed/scipost_versions.csv, data/processed/scipost_all.csv")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        download()
    elif cmd == "build":
        build()
    else:
        sys.exit("usage: python src/download_scipost.py download | build")
