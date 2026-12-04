import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

API = "https://api.elifesciences.org/reviewed-preprints"
EPP = "https://prod--epp.elifesciences.org/api/preprints/{}"
RAW, PROC = Path("data/raw/elife"), Path("data/processed")
LIST_FILE, EPP_FILE = RAW / "list.jsonl", RAW / "epp.jsonl"
WORKERS = 6
HEAD = {"User-Agent": "VSE master thesis (research on peer review)"}

# eLife common vocabulary, ordered from lowest to highest
SIGNIFICANCE = ["useful", "valuable", "important", "fundamental", "landmark"]
STRENGTH = ["inadequate", "incomplete", "solid", "convincing", "compelling", "exceptional"]
WORD = {w: i + 1 for i, w in enumerate(SIGNIFICANCE)} | {w: i + 1 for i, w in enumerate(STRENGTH)}


def get(url, **params):
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, headers=HEAD, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(30)
            print(f"  {r.status_code} on {r.url}, retry {attempt + 1}")
        except requests.RequestException as e:
            print(f"  {type(e).__name__}, retry {attempt + 1}")
        time.sleep(3 * (attempt + 1))
    return None


# download
def download():
    RAW.mkdir(parents=True, exist_ok=True)
    if LIST_FILE.exists() and "--refresh-list" not in sys.argv:
        items = list(read_jsonl(LIST_FILE))
        print(f"using saved list: {len(items)} items (add --refresh-list to download it again)")
        return download_details(items)
    items, page = [], 1
    while True:
        data = get(API, **{"per-page": 100, "page": page})
        batch = (data or {}).get("items", [])
        if not batch:
            break
        items += batch
        print(f"list page {page}: {len(items)} / {data.get('total')}")
        page += 1
        time.sleep(0.3)
    with LIST_FILE.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"saved {len(items)} list items -> {LIST_FILE}")
    download_details(items)


def download_details(items):
    if EPP_FILE.exists() and EPP_FILE.stat().st_size:
        with EPP_FILE.open("rb") as fb:
            fb.seek(-1, 2)
            if fb.read(1) != b"\n":
                with EPP_FILE.open("a", encoding="utf-8") as fa:
                    fa.write("\n")
    done = saved_ids()
    todo = [it["id"] for it in items if it["id"] not in done]
    print(f"EPP details: {len(done)} already saved, {len(todo)} to download")
    with EPP_FILE.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(get, EPP.format(rid)): rid for rid in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            rid, d = futures[fut], fut.result()
            if d is not None:
                d["_id"] = rid
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
            if i % 100 == 0:
                print(f"  {i} / {len(todo)}")
    print(f"done -> {EPP_FILE} ({len(saved_ids())} saved)")


def saved_ids():
    done = set()
    if EPP_FILE.exists():
        for line in EPP_FILE.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def read_jsonl(path):
    for line in path.open(encoding="utf-8"):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            pass


# build
def terms_from_text(text, vocab):
    text = text or ""
    bold = " ".join(re.findall(r"<(?:strong|b)>(.*?)</(?:strong|b)>", text, flags=re.I | re.S)).lower()
    found = [w for w in vocab if re.search(rf"\b{w}\b", bold)]
    if found:
        return found
    plain = re.sub(r"<[^>]+>", " ", text).lower()
    return [w for w in vocab if re.search(rf"\b{w}\b", plain)]


def summary(terms):
    """min / max of the ordinal codes of a list of terms."""
    codes = [WORD[w] for w in terms if w in WORD]
    return (min(codes), max(codes)) if codes else (None, None)


def country(aff):
    parts = [p.strip() for p in (aff or "").split(",") if p.strip()]
    return parts[-1] if parts else None


def version_key(k):
    m = re.search(r"v(\d+)$", k)
    return int(m.group(1)) if m else 0


def build():
    PROC.mkdir(parents=True, exist_ok=True)
    lst = {it["id"]: it for it in read_jsonl(LIST_FILE)}
    rows = []
    seen = set()
    for d in read_jsonl(EPP_FILE):
        rid = d.get("_id")
        if rid is None or rid in seen:
            continue
        seen.add(rid)
        it = lst.get(rid, {})
        art = (d.get("article") or {})
        inner = art.get("article") or {}
        authors = inner.get("authors") or []
        affs = [[a.get("name") for a in (au.get("affiliations") or [])] for au in authors]
        first_aff = affs[0][0] if affs and affs[0] else None
        last_aff = affs[-1][0] if affs and affs[-1] else None

        versions = d.get("versions") or {}
        vkeys = sorted(versions, key=version_key)
        v1 = versions.get(vkeys[0], {}) if vkeys else {}
        v1_text = ((v1.get("peerReview") or {}).get("evaluationSummary") or {}).get("text")
        sig_v1, str_v1 = terms_from_text(v1_text, SIGNIFICANCE), terms_from_text(v1_text, STRENGTH)

        ea = it.get("elifeAssessment") or {}
        sig_cur, str_cur = ea.get("significance") or [], ea.get("strength") or []
        subjects = [s.get("name") for s in it.get("subjects") or []]

        rows.append(dict(
            id=rid, title=it.get("title") or inner.get("title"),
            year=int(str(v1.get("published") or it.get("reviewedDate") or "0")[:4] or 0),
            reviewed_date=it.get("reviewedDate"),
            subject=subjects[0] if subjects else None, n_subjects=len(subjects),
            subjects="; ".join(s for s in subjects if s),
            n_authors=len(authors), first_affiliation=first_aff, last_affiliation=last_aff,
            first_country=country(first_aff), last_country=country(last_aff),
            n_versions=len(vkeys), n_reviews=len((art.get("peerReview") or {}).get("reviews") or []),
            v1_terms_bold=bool(re.search(r"<(?:strong|b)>", v1_text or "", flags=re.I)),
            significance_v1="; ".join(sig_v1), strength_v1="; ".join(str_v1),
            sig_v1_min=summary(sig_v1)[0], sig_v1_max=summary(sig_v1)[1],
            str_v1_min=summary(str_v1)[0], str_v1_max=summary(str_v1)[1],
            significance_cur="; ".join(sig_cur), strength_cur="; ".join(str_cur),
            sig_cur_min=summary(sig_cur)[0], sig_cur_max=summary(sig_cur)[1],
            str_cur_min=summary(str_cur)[0], str_cur_max=summary(str_cur)[1],
        ))
    df = pd.DataFrame(rows)
    out = PROC / "elife_all.csv"
    df.to_csv(out, index=False)

    print(f"saved {len(df)} preprints -> {out}")
    print("\nper year:", df.year.value_counts().sort_index().to_dict())
    print("with first-author affiliation:", round(df.first_affiliation.notna().mean(), 3))
    print("v1 terms found  - significance:", round(df.sig_v1_min.notna().mean(), 3),
          "| strength:", round(df.str_v1_min.notna().mean(), 3))
    print("v1 assessments with bold terms:", round(df.v1_terms_bold.mean(), 3))
    print("\nsignificance v1:", df.significance_v1.value_counts().head(8).to_dict())
    print("strength v1:", df.strength_v1.value_counts().head(8).to_dict())
    print("\ntop subjects:", df.subject.value_counts().head(10).to_dict())
    print("top countries (last author):", df.last_country.value_counts().head(10).to_dict())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        download()
    elif cmd == "build":
        build()
    else:
        sys.exit("usage: python src/download_elife.py download | build")