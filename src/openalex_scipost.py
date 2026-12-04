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

RAW = Path("data/raw/scipost/submissions.jsonl")
CACHE = Path("data/raw/scipost/openalex_cache.jsonl")
PROC = Path("data/processed")
OA = "https://api.openalex.org/works/doi:{}"
WORKERS, TOP_N = 4, 50
RESEARCH_JOURNALS = {"SciPost Physics", "SciPost Physics Core"}
ENGLISH_OFFICIAL = {"US", "GB", "CA", "AU", "NZ", "IE", "IN", "SG", "ZA", "NG", "KE", "GH", "UG",
                    "PK", "PH", "MT", "JM", "RW", "TZ", "ZW", "BW", "ZM", "MW", "CM", "HK"}


# identifiers
def publication_dois(pubs):
    text = json.dumps(pubs or [])
    labels = re.findall(r"SciPost[A-Za-z]*\.\d+\.\d+\.\d+", text)
    return sorted({f"10.21468/{l}" for l in labels})


def arxiv_doi(ident):
    m = re.match(r"^(\d{4}\.\d{4,5})", str(ident or ""))
    return f"10.48550/arXiv.{m.group(1)}" if m else None


def thread_dois():
    cand = {}
    for line in RAW.open(encoding="utf-8"):
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = s.get("thread_hash")
        c = cand.setdefault(t, {"pub": [], "arxiv": []})
        c["pub"] += publication_dois(s.get("publications"))
        a = arxiv_doi((s.get("preprint") or {}).get("identifier_w_vn_nr"))
        if a:
            c["arxiv"].append(a)
    return {t: list(dict.fromkeys(c["pub"] + c["arxiv"])) for t, c in cand.items()}


# fetch
def query(doi):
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


def slim(work):
    out = []
    for a in (work or {}).get("authorships") or []:
        insts = [dict(id=i.get("id"), ror=i.get("ror"), name=i.get("display_name"),
                      country=i.get("country_code"), type=i.get("type"))
                 for i in a.get("institutions") or []]
        out.append(dict(position=a.get("author_position"), institutions=insts,
                        countries=a.get("countries") or []))
    return dict(openalex_id=(work or {}).get("id"), year=(work or {}).get("publication_year"),
                authorships=out)


def read_cache():
    done = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            try:
                d = json.loads(line)
                done[d["doi"]] = d
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def fetch():
    cands = thread_dois()
    all_dois = sorted({d for ds in cands.values() for d in ds})
    done = read_cache()
    todo = [d for d in all_dois if d not in done]
    print(f"threads: {len(cands)} | with a DOI candidate: {sum(bool(v) for v in cands.values())} | "
          f"DOIs: {len(all_dois)} | cached: {len(done)} | to query: {len(todo)}")
    if CACHE.exists() and CACHE.stat().st_size:
        with CACHE.open("rb") as fb:
            fb.seek(-1, 2)
            if fb.read(1) != b"\n":
                CACHE.open("a").write("\n")
    with CACHE.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(query, d): d for d in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            doi, work = futures[fut], fut.result()
            if work is None:
                continue
            f.write(json.dumps({"doi": doi, "found": bool(work), **slim(work)}, ensure_ascii=False) + "\n")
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
    df = pd.read_csv(PROC / "scipost_all.csv")
    cands, cache = thread_dois(), read_cache()
    rows = []
    for t in df.thread:
        hit = next((cache[d] for d in cands.get(t, []) if cache.get(d, {}).get("found")), None)
        auth = (hit or {}).get("authorships") or []
        f, l = pick(auth, "first"), pick(auth, "last")
        rows.append(dict(thread=t, oa_found=hit is not None, oa_doi=(hit or {}).get("doi"),
                         oa_n_authors=len(auth),
                         first_institution=f.get("name"), first_ror=f.get("ror"),
                         first_country=f.get("country"), first_inst_type=f.get("type"),
                         last_institution=l.get("name"), last_ror=l.get("ror"),
                         last_country=l.get("country"), last_inst_type=l.get("type")))
    oa = pd.DataFrame(rows)
    df = df.merge(oa, on="thread", how="left")

    for who in ("first", "last"):
        df[f"{who}_english"] = df[f"{who}_country"].map(
            lambda c: np.nan if not isinstance(c, str) else float(c in ENGLISH_OFFICIAL))
    df["any_company"] = ((df.first_inst_type == "company") | (df.last_inst_type == "company")).astype(int)
    df["research_journal"] = df.journal.isin(RESEARCH_JOURNALS).astype(int)
    df["interdisciplinary"] = (df.n_specialties >= 2).astype(int)

    # prestige from research-journal papers only
    base = df[df.research_journal == 1]
    long = pd.concat([base[["thread", "year", "first_ror"]].rename(columns={"first_ror": "r"}),
                      base[["thread", "year", "last_ror"]].rename(columns={"last_ror": "r"})]).dropna()
    long = long.drop_duplicates(["thread", "r"])
    top = {}
    for y in sorted(df.year.unique()):
        prev = long[long.year < y]
        top[y] = set(prev.r.value_counts().head(TOP_N).index) if prev.thread.nunique() >= 500 else None
    df["top_hist"] = [np.nan if top.get(y) is None else float(f in top[y] or l in top[y])
                      for y, f, l in zip(df.year, df.first_ror, df.last_ror)]
    pooled = set(long.r.value_counts().head(TOP_N).index)
    df["top_pooled"] = [float(f in pooled or l in pooled) if (pd.notna(f) or pd.notna(l)) else np.nan
                        for f, l in zip(df.first_ror, df.last_ror)]

    out = PROC / "scipost_all_oa.csv"
    df.to_csv(out, index=False)
    r = df[df.research_journal == 1]
    print(f"saved {len(df)} threads -> {out}  (research journals: {len(r)})")
    print("found in OpenAlex (research journals):", round(r.oa_found.mean(), 3),
          "| published:", round(r[r.published].oa_found.mean(), 3) if "published" in r else "-",
          "| not published:", round(r[~r.published].oa_found.mean(), 3) if "published" in r else "-")
    print("with institution  first:", round(r.first_ror.notna().mean(), 3),
          "| last:", round(r.last_ror.notna().mean(), 3))
    print("top countries (last author):", r.last_country.value_counts().head(10).to_dict())
    print("English-official share (last author):", round(r.last_english.mean(), 3))
    print("share top_hist per year:", r.groupby("year").top_hist.mean().round(2).to_dict())
    print("share top_pooled:", round(r.top_pooled.mean(), 3),
          "| any company:", round(r.any_company.mean(), 3),
          "| interdisciplinary:", round(r.interdisciplinary.mean(), 3))
    print("\nmost frequent institutions:",
          pd.concat([r.first_institution, r.last_institution]).value_counts().head(10).to_dict())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "build":
        build()
    else:
        sys.exit("usage: python src/openalex_scipost.py fetch | build")
