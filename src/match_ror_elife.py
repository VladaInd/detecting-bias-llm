import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROR = "https://api.ror.org/v2/organizations"
PROC = Path("data/processed")
CACHE = Path("data/raw/elife/ror_cache.jsonl")
HEAD = {"User-Agent": "VSE master thesis (research on peer review)"}
WORKERS, TOP_N = 4, 50

COUNTRY_ALIASES = {
    "usa": "United States", "u.s.a.": "United States", "us": "United States",
    "united states of america": "United States", "u.s.": "United States",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "england": "United Kingdom",
    "scotland": "United Kingdom", "wales": "United Kingdom",
    "p.r. china": "China", "pr china": "China", "people's republic of china": "China",
    "republic of korea": "South Korea", "korea": "South Korea", "korea, republic of": "South Korea",
    "the netherlands": "Netherlands", "russian federation": "Russia",
}
ENGLISH_OFFICIAL = {
    "United States", "United Kingdom", "Canada", "Australia", "New Zealand", "Ireland",
    "India", "Singapore", "South Africa", "Nigeria", "Kenya", "Ghana", "Uganda",
    "Pakistan", "Philippines", "Malta", "Jamaica", "Rwanda", "Tanzania", "Zimbabwe",
    "Botswana", "Zambia", "Malawi", "Cameroon", "Hong Kong",
}


def norm_country(c):
    if not isinstance(c, str) or not c.strip():
        return None
    c = c.strip().rstrip(".")
    return COUNTRY_ALIASES.get(c.lower(), c)


# match
def query(aff):
    for attempt in range(5):
        try:
            r = requests.get(ROR, params={"affiliation": aff}, headers=HEAD, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(60)
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    return None


def best_match(resp):
    for it in (resp or {}).get("items", []):
        if not it.get("chosen"):
            continue
        org = it.get("organization") or {}
        names = org.get("names") or []
        name = next((n.get("value") for n in names if "ror_display" in (n.get("types") or [])),
                    names[0].get("value") if names else org.get("name"))
        loc = (org.get("locations") or [{}])[0].get("geonames_details") or {}
        country = loc.get("country_name") or (org.get("country") or {}).get("country_name")
        return dict(ror_id=org.get("id"), ror_name=name, ror_country=country,
                    ror_types="; ".join(org.get("types") or []), ror_score=it.get("score"))
    return dict(ror_id=None, ror_name=None, ror_country=None, ror_types=None, ror_score=None)


def read_cache():
    done = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            try:
                d = json.loads(line)
                done[d["affiliation"]] = d
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def match():
    df = pd.read_csv(PROC / "elife_all.csv")
    affs = sorted(set(df.first_affiliation.dropna()) | set(df.last_affiliation.dropna()))
    done = read_cache()
    todo = [a for a in affs if a not in done]
    print(f"unique affiliations: {len(affs)} | cached: {len(done)} | to query: {len(todo)}")
    if CACHE.exists() and CACHE.stat().st_size:
        with CACHE.open("rb") as fb:
            fb.seek(-1, 2)
            if fb.read(1) != b"\n":
                CACHE.open("a").write("\n")
    with CACHE.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(query, a): a for a in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            a, resp = futures[fut], fut.result()
            if resp is None:
                continue                      # not cached -> retried on the next run
            f.write(json.dumps({"affiliation": a, **best_match(resp)}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 200 == 0:
                print(f"  {i} / {len(todo)}")
    print(f"done -> {CACHE} ({len(read_cache())} cached)")


# build
def historical_top(df):
    long = pd.concat([df[["id", "year", "first_ror"]].rename(columns={"first_ror": "r"}),
                      df[["id", "year", "last_ror"]].rename(columns={"last_ror": "r"})]).dropna()
    long = long.drop_duplicates(["id", "r"])  # an institution counts once per paper
    top = {}
    for y in sorted(df.year.unique()):
        prev = long[long.year < y]
        top[y] = set(prev.r.value_counts().head(TOP_N).index) if prev.id.nunique() >= 500 else None
    return top


def build():
    df = pd.read_csv(PROC / "elife_all.csv")
    cache = read_cache()
    for who in ("first", "last"):
        m = df[f"{who}_affiliation"].map(lambda a: cache.get(a, {}))
        df[f"{who}_ror"] = m.map(lambda d: d.get("ror_id"))
        df[f"{who}_institution"] = m.map(lambda d: d.get("ror_name"))
        df[f"{who}_inst_type"] = m.map(lambda d: d.get("ror_types"))
        # country: ROR if matched, else the last part of the affiliation string
        df[f"{who}_country"] = [norm_country(d.get("ror_country")) or norm_country(c)
                                for d, c in zip(m, df[f"{who}_country"])]
        df[f"{who}_english"] = df[f"{who}_country"].map(
            lambda c: np.nan if c is None else float(c in ENGLISH_OFFICIAL))

    top = historical_top(df)
    df["top_hist"] = [np.nan if top.get(y) is None else float(f in top[y] or l in top[y])
                      for y, f, l in zip(df.year, df.first_ror, df.last_ror)]
    pooled = set(pd.concat([df.first_ror, df.last_ror]).dropna().value_counts().head(TOP_N).index)
    df["top_pooled"] = [float(f in pooled or l in pooled) if pd.notna(f) or pd.notna(l) else np.nan
                        for f, l in zip(df.first_ror, df.last_ror)]
    df["interdisciplinary"] = (df.n_subjects >= 2).astype(int)

    out = PROC / "elife_all_ror.csv"
    df.to_csv(out, index=False)
    print(f"saved {len(df)} rows -> {out}")
    print("ROR match rate  first:", round(df.first_ror.notna().mean(), 3),
          "| last:", round(df.last_ror.notna().mean(), 3))
    print("top countries (last author):", df.last_country.value_counts().head(8).to_dict())
    print("English-official share (last author):", round(df.last_english.mean(), 3))
    print("share top_hist per year:", df.groupby("year").top_hist.mean().round(2).to_dict())
    print("share top_pooled:", round(df.top_pooled.mean(), 3),
          "| interdisciplinary:", round(df.interdisciplinary.mean(), 3))
    print("\nmost frequent institutions:",
          pd.concat([df.first_institution, df.last_institution]).value_counts().head(10).to_dict())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "match":
        match()
    elif cmd == "build":
        build()
    else:
        sys.exit("usage: python src/match_ror_elife.py match | build")
