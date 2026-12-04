import argparse, json, os, time
from pathlib import Path

import pandas as pd
import openreview

RAW, PROC = Path("data/raw"), Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)
CACHE = RAW / "profiles.jsonl"
BATCH = 100

INDUSTRY = ("google.com", "deepmind.com", "meta.com", "fb.com", "microsoft.com", "openai.com",
            "amazon.com", "apple.com", "nvidia.com", "ibm.com", "baidu.com", "alibaba-inc.com",
            "tencent.com", "huawei.com", "bytedance.com", "samsung.com", "intel.com",
            "salesforce.com", "adobe.com", "uber.com", "twitter.com", "anthropic.com", "sony.com")


def is_industry(domain):
    d = (domain or "").lower()
    return any(d == x or d.endswith("." + x) for x in INDUSTRY)


# profiles

def client():
    u, p = os.getenv("OPENREVIEW_USERNAME"), os.getenv("OPENREVIEW_PASSWORD")
    if not (u and p):
        raise SystemExit("Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD first (export ...).")
    return openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net", username=u, password=p)


def load_cache():
    cache = {}
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                cache[rec["query"]] = rec["profile"]
    return cache


def fetch_profiles(c, ids, cache):
    todo = [i for i in ids if i not in cache]
    print(f"profiles: {len(ids)} needed, {len(ids) - len(todo)} cached, {len(todo)} to fetch")
    with open(CACHE, "a", encoding="utf-8") as out:
        for k in range(0, len(todo), BATCH):
            batch = todo[k:k + BATCH]
            for attempt in range(5):
                try:
                    profs = c.search_profiles(ids=batch)
                    break
                except Exception as e:
                    wait = 10 * (attempt + 1)
                    print(f"  error ({type(e).__name__}: {str(e)[:100]}), retry in {wait}s")
                    time.sleep(wait)
            else:
                print("  batch skipped after 5 errors")
                continue
            found = {}
            for p in profs:
                pj = p.to_json() if hasattr(p, "to_json") else p
                names = [n.get("username") for n in pj.get("content", {}).get("names", []) if n.get("username")]
                for key in set(names + [pj.get("id")]):
                    found[key] = pj
            for q in batch:
                prof = found.get(q)
                cache[q] = prof
                out.write(json.dumps({"query": q, "profile": prof}, ensure_ascii=False) + "\n")
            done = min(k + BATCH, len(todo))
            if done % 1000 < BATCH or done == len(todo):
                print(f"  {done}/{len(todo)}")
    return cache


# affiliation at submission time

def affiliation(profile, year):
    if not profile:
        return None
    hist = profile.get("content", {}).get("history") or []
    best, best_score = None, None
    for h in hist:
        inst = h.get("institution") or {}
        if not (inst.get("name") or inst.get("domain")):
            continue
        start = h.get("start") or 0
        end = h.get("end") or 9999
        try:
            start, end = int(start), int(end)
        except (TypeError, ValueError):
            start, end = 0, 9999
        active = start <= year <= end
        score = (active, -abs(year - start))      # prefer active, then closest start
        if best_score is None or score > best_score:
            best, best_score = h, score
    if best is None:
        return None
    inst = best.get("institution") or {}
    return dict(inst=inst.get("name"), domain=(inst.get("domain") or "").lower() or None,
                country=inst.get("country"), position=best.get("position"),
                active=best_score[0])


def from_email(aid):
    if isinstance(aid, str) and "@" in aid:
        return dict(inst=None, domain=aid.split("@")[-1].lower(), country=None, position=None, active=None)
    return None


def paper_row(pid, ids, year, cache):
    affs = []
    for a in ids:
        af = affiliation(cache.get(a), year) if a.startswith("~") else from_email(a)
        affs.append(af)
    first, last = (affs[0] if affs else None), (affs[-1] if affs else None)
    doms = sorted({x["domain"] for x in affs if x and x.get("domain")})
    countries = sorted({x["country"] for x in affs if x and x.get("country")})
    g = lambda x, k: (x or {}).get(k)
    return dict(
        id=pid,
        first_inst=g(first, "inst"), first_domain=g(first, "domain"), first_country=g(first, "country"),
        first_position=g(first, "position"),
        last_inst=g(last, "inst"), last_domain=g(last, "domain"), last_country=g(last, "country"),
        last_position=g(last, "position"),
        all_domains="; ".join(doms), all_countries="; ".join(countries),
        n_authors=len(ids), n_with_affil=sum(1 for x in affs if x and (x.get("inst") or x.get("domain"))),
        any_industry=any(is_industry(d) for d in doms),
        first_industry=is_industry(g(first, "domain")),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, required=True)
    args = ap.parse_args()

    papers = {}
    for y in args.years:
        df = pd.read_csv(RAW / f"iclr_{y}_papers.csv", usecols=["id", "authorids"])
        papers[y] = df
    all_ids = sorted({a.strip() for y in papers for s in papers[y].authorids.dropna()
                      for a in s.split(";") if a.strip().startswith("~")})

    c = client()
    cache = fetch_profiles(c, all_ids, load_cache())

    for y, df in papers.items():
        rows = []
        for pid, s in zip(df.id, df.authorids.fillna("")):
            ids = [a.strip() for a in s.split(";") if a.strip()]
            rows.append(paper_row(pid, ids, y, cache))
        out = pd.DataFrame(rows)
        out.to_csv(PROC / f"iclr_{y}_affil.csv", index=False)
        print(f"[{y}] {len(out)} papers | first author with institution: {out.first_inst.notna().sum()} "
              f"| with domain: {out.first_domain.notna().sum()} | with country: {out.first_country.notna().sum()} "
              f"| any industry: {out.any_industry.sum()}")
        print("  top first-author institutions:", out.first_inst.value_counts().head(8).to_dict())
