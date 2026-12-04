import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PAPERS = Path("data/processed/nlpeer_papers.csv")
CACHE = Path("data/raw/nlpeer/openalex_f1000_cache.jsonl")
OUT = Path("data/processed/f1000_papers_oa.csv")
OA = "https://api.openalex.org/works/doi:{}"
WORKERS, TOP_N, MIN_PREV = 4, 50, 500
ENGLISH_OFFICIAL = {"US", "GB", "CA", "AU", "NZ", "IE", "IN", "SG", "ZA", "NG", "KE", "GH", "UG",
                    "PK", "PH", "MT", "JM", "RW", "TZ", "ZW", "BW", "ZM", "MW", "CM", "HK"}


# identifiers
def doi_variants(doi):
    doi = str(doi).strip()
    out = [doi]
    m = re.match(r"^(.*)\.v(\d+)$", doi)            # ...1-1.v1  ->  ...1-1.1 and ...1-1
    if m:
        out += [f"{m.group(1)}.{m.group(2)}", m.group(1)]
    return list(dict.fromkeys(out))


def first_version_dois():
    """{paper_id: DOI of the earliest version}"""
    p = pd.read_csv(PAPERS, low_memory=False)
    p = p[p.dataset == "F1000"].copy()
    p["vno"] = p.version.str.extract(r"(\d+)").astype(float)
    p = p.dropna(subset=["ver.doi"]).sort_values(["paper_id", "vno"])
    return p.groupby("paper_id")["ver.doi"].first().to_dict()


# fetch
def get(doi):
    params = {"mailto": os.getenv("OPENALEX_MAILTO")} if os.getenv("OPENALEX_MAILTO") else {}
    for attempt in range(5):
        try:
            r = requests.get(OA.format(doi), params=params, timeout=60,
                             headers={"User-Agent": "VSE master thesis (research on peer review)"})
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return {}
            if r.status_code == 429:
                time.sleep(30)
        except (requests.RequestException, ValueError):
            pass
        time.sleep(3 * (attempt + 1))
    return None


def query(doi):
    for d in doi_variants(doi):
        w = get(d)
        if w is None:
            return None, d
        if w:
            return w, d
    return {}, doi


def slim(work):
    auth = []
    for a in (work or {}).get("authorships") or []:
        insts = [dict(ror=i.get("ror"), name=i.get("display_name"),
                      country=i.get("country_code"), type=i.get("type"))
                 for i in a.get("institutions") or []]
        auth.append(dict(position=a.get("author_position"), institutions=insts,
                         countries=a.get("countries") or []))
    topics = [dict(score=t.get("score"),
                   subfield=(t.get("subfield") or {}).get("display_name"),
                   field=(t.get("field") or {}).get("display_name"),
                   domain=(t.get("domain") or {}).get("display_name"))
              for t in (work or {}).get("topics") or []]
    return dict(openalex_id=(work or {}).get("id"), year=(work or {}).get("publication_year"),
                type=(work or {}).get("type"), authorships=auth, topics=topics)


def read_cache():
    done = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            try:
                d = json.loads(line)
                done[d["paper_id"]] = d
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def fetch():
    dois = first_version_dois()
    done = read_cache()
    todo = {pid: d for pid, d in dois.items() if pid not in done}
    print(f"F1000 papers with a DOI: {len(dois)} | cached: {len(done)} | to query: {len(todo)}")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and CACHE.stat().st_size:
        with CACHE.open("rb") as fb:
            fb.seek(-1, 2)
            if fb.read(1) != b"\n":
                CACHE.open("a").write("\n")
    with CACHE.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(query, d): pid for pid, d in todo.items()}
        for i, fut in enumerate(as_completed(futures), 1):
            pid = futures[fut]
            work, used = fut.result()
            if work is None:
                continue
            f.write(json.dumps({"paper_id": pid, "doi": dois[pid], "doi_used": used,
                                "found": bool(work), **slim(work)}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 250 == 0:
                print(f"  {i} / {len(todo)}")
    print(f"done -> {CACHE} ({len(read_cache())} cached)")


# build
def pick(authorships, position):
    seq = authorships if position == "first" else list(reversed(authorships))
    for a in seq[:1]:
        for i in a.get("institutions") or []:
            return i
        if a.get("countries"):
            return {"country": a["countries"][0]}
    return {}


def build():
    cache = read_cache()
    if not cache:
        sys.exit("Cache is empty. Run 'fetch' first.")
    rows = []
    for pid, d in cache.items():
        auth = d.get("authorships") or []
        f, l = pick(auth, "first"), pick(auth, "last")
        topics = d.get("topics") or []
        fields = {t["field"] for t in topics if t.get("field")}
        rows.append(dict(
            paper_id=pid, doi_v1=d.get("doi"), oa_found=d.get("found"), year=d.get("year"),
            n_authors=len(auth),
            first_institution=f.get("name"), first_ror=f.get("ror"), first_country=f.get("country"),
            first_inst_type=f.get("type"),
            last_institution=l.get("name"), last_ror=l.get("ror"), last_country=l.get("country"),
            last_inst_type=l.get("type"),
            primary_domain=topics[0]["domain"] if topics else None,
            primary_field=topics[0]["field"] if topics else None,
            primary_subfield=topics[0]["subfield"] if topics else None,
            n_topic_fields=len(fields),
            topic_fields="; ".join(sorted(fields)),
        ))
    df = pd.DataFrame(rows)
    for who in ("first", "last"):
        df[f"{who}_english"] = df[f"{who}_country"].map(
            lambda c: np.nan if not isinstance(c, str) else float(c in ENGLISH_OFFICIAL))
    df["interdisciplinary"] = np.where(df.n_topic_fields > 0, (df.n_topic_fields >= 2).astype(float), np.nan)

    # prestige: top 50 institutions by F1000 papers in previous years (first or last author)
    long = pd.concat([df[["paper_id", "year", "first_ror"]].rename(columns={"first_ror": "r"}),
                      df[["paper_id", "year", "last_ror"]].rename(columns={"last_ror": "r"})]).dropna()
    long = long.drop_duplicates(["paper_id", "r"])
    top = {}
    for y in sorted(df.year.dropna().unique()):
        prev = long[long.year < y]
        top[y] = set(prev.r.value_counts().head(TOP_N).index) if prev.paper_id.nunique() >= MIN_PREV else None
    df["top_hist"] = [np.nan if top.get(y) is None else float(f in top[y] or l in top[y])
                      for y, f, l in zip(df.year, df.first_ror, df.last_ror)]
    pooled = set(long.r.value_counts().head(TOP_N).index)
    df["top_pooled"] = [float(f in pooled or l in pooled) if (pd.notna(f) or pd.notna(l)) else np.nan
                        for f, l in zip(df.first_ror, df.last_ror)]

    df.to_csv(OUT, index=False)
    print(f"saved {len(df)} papers -> {OUT}")
    print("found in OpenAlex:", round(df.oa_found.mean(), 3),
          "| institution first:", round(df.first_ror.notna().mean(), 3),
          "| last:", round(df.last_ror.notna().mean(), 3))
    print("papers per year:", df.year.value_counts().sort_index().to_dict())
    print("top countries (last author):", df.last_country.value_counts().head(10).to_dict())
    print("English-official share (last author):", round(df.last_english.mean(), 3))
    print("share top_hist per year:", df.groupby("year").top_hist.mean().round(2).to_dict())
    print("share top_pooled:", round(df.top_pooled.mean(), 3))
    print("primary fields:", df.primary_field.value_counts().head(10).to_dict())
    print("interdisciplinary (>=2 fields among topics):", round(df.interdisciplinary.mean(), 3))
    print("most frequent institutions:",
          pd.concat([df.first_institution, df.last_institution]).value_counts().head(10).to_dict())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "build":
        build()
    else:
        sys.exit("usage: python src/openalex_f1000.py fetch | build")
