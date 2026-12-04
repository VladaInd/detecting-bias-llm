import argparse, json, os, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import openreview

OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)


def val(x):
    if isinstance(x, dict) and "value" in x:
        return x["value"]
    return x


def first_number(x):
    if x is None:
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    m = re.match(r"\s*(-?\d+(\.\d+)?)", str(x))
    return float(m.group(1)) if m else np.nan


def invitations_of(note):
    inv = []
    if isinstance(note, dict):
        inv += [note.get("invitation") or ""] + list(note.get("invitations") or [])
    else:
        inv += [getattr(note, "invitation", "") or ""] + list(getattr(note, "invitations", []) or [])
    return " ".join(inv)


def note_to_dict(n):
    if isinstance(n, dict):
        return n
    d = n.to_json()
    det = getattr(n, "details", None)
    if det is not None:
        d["details"] = det
    return d


def login_kwargs():
    u, p = os.getenv("OPENREVIEW_USERNAME"), os.getenv("OPENREVIEW_PASSWORD")
    return {"username": u, "password": p} if u and p else {}


# download

_CLIENTS = {}


def get_client(version):
    if version in _CLIENTS:
        return _CLIENTS[version]
    kw = login_kwargs()
    for attempt in range(5):
        try:
            if version == "v2":
                c = openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net", **kw)
            else:
                c = openreview.Client(baseurl="https://api.openreview.net", **kw)
            _CLIENTS[version] = c
            return c
        except Exception as e:
            if "RateLimit" in str(e) or "429" in str(e):
                print(f"  login rate limit, waiting 60s ...")
                time.sleep(60)
            else:
                raise
    raise RuntimeError("Could not log in after 5 attempts")


VENUES = {"ICLR": "ICLR.cc", "NEURIPS": "NeurIPS.cc"}


def download_year(year, venue="ICLR"):
    prefix = f"{VENUES[venue.upper()]}/{year}/Conference"
    # API v2
    try:
        c2 = get_client("v2")
        notes = c2.get_all_notes(invitation=f"{prefix}/-/Submission",
                                 details="replies")
        if notes:
            print(f"[{year}] API v2: {len(notes)} submissions")
            return [note_to_dict(n) for n in notes], "v2"
    except Exception as e:
        print(f"[{year}] API v2 failed: {type(e).__name__}: {str(e)[:150]}")

    # API v1
    c1 = get_client("v1")
    for inv in [f"{prefix}/-/Blind_Submission",
                f"{prefix}/-/Submission"]:
        try:
            notes = c1.get_all_notes(invitation=inv, details="directReplies,original")
        except Exception as e:
            print(f"[{year}] API v1 {inv} failed: {type(e).__name__}: {str(e)[:150]}")
            continue
        if notes:
            print(f"[{year}] API v1 ({inv.split('/')[-1]}): {len(notes)} submissions")
            return [note_to_dict(n) for n in notes], "v1"
    raise RuntimeError(f"No submissions found for {venue} {year}")


#  parse into one row per paper

def parse(notes, year, api, venue_name="ICLR"):
    rows = []
    for n in notes:
        content = n.get("content", {})
        details = n.get("details", {}) or {}
        replies = details.get("replies") or details.get("directReplies") or []

        # authors: v1 blind submissions hide them, the 'original' note has them
        orig = (details.get("original") or {}).get("content", {})
        authors = val(orig.get("authors")) or val(content.get("authors")) or []
        authorids = val(orig.get("authorids")) or val(content.get("authorids")) or []
        if authors == ["Anonymous"]:
            authors = []
        if isinstance(authors, str):
            authors = [authors]

        ratings, confs, decision, meta_decision = [], [], None, None
        for r in replies:
            inv = invitations_of(r)
            rc = r.get("content", {})
            if "Official_Review" in inv or inv.endswith("/Review"):
                ratings.append(first_number(val(rc.get("rating") or rc.get("recommendation"))))
                confs.append(first_number(val(rc.get("confidence"))))
            elif "Decision" in inv:
                decision = val(rc.get("decision") or rc.get("recommendation"))
            elif "Meta_Review" in inv:
                # ICLR 2019: the final decision is the meta-review's 'recommendation'
                meta_decision = val(rc.get("recommendation") or rc.get("decision"))
        if decision is None:
            decision = meta_decision

        venue = str(val(content.get("venue")) or "")
        if decision is None and venue:
            decision = venue                      # e.g. 'ICLR 2024 poster'
        dec = str(decision or "").lower()
        accepted = (("accept" in dec or "poster" in dec or "oral" in dec or "spotlight" in dec)
                    and "reject" not in dec and "submitted to" not in dec)
        withdrawn = "withdraw" in (dec + " " + venue.lower() + " " + invitations_of(n).lower())

        ratings = [x for x in ratings if not np.isnan(x)]
        confs = [x for x in confs if not np.isnan(x)]
        domains = sorted({a.split("@")[-1].lower() for a in authorids
                          if isinstance(a, str) and "@" in a})

        rows.append(dict(
            venue_name=venue_name, year=year, api=api, id=n.get("id"), forum=n.get("forum"),
            title=val(content.get("title")),
            abstract=val(content.get("abstract")),
            keywords="; ".join(val(content.get("keywords")) or []),
            authors="; ".join(authors),
            authorids="; ".join(a for a in authorids if isinstance(a, str)),
            email_domains="; ".join(domains),
            n_authors=len(authors),
            n_reviews=len(ratings),
            ratings="; ".join(str(x) for x in ratings),
            mean_rating=np.mean(ratings) if ratings else np.nan,
            sd_rating=np.std(ratings) if len(ratings) > 1 else np.nan,
            mean_confidence=np.mean(confs) if confs else np.nan,
            decision=decision, accepted=accepted, withdrawn=withdrawn,
        ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", default="ICLR", type=str.upper, choices=sorted(VENUES))
    ap.add_argument("--years", nargs="+", type=int, required=True)
    args = ap.parse_args()
    name = {"ICLR": "ICLR", "NEURIPS": "NeurIPS"}[args.venue]
    v = args.venue.lower()

    for y in args.years:
        t = time.time()
        notes, api = download_year(y, args.venue)
        with open(OUT / f"raw_{v}_{y}.jsonl", "w", encoding="utf-8") as f:
            for n in notes:
                f.write(json.dumps(n, ensure_ascii=False) + "\n")
        df = parse(notes, y, api, name)
        df.to_csv(OUT / f"{v}_{y}_papers.csv", index=False)
        print(f"[{name} {y}] saved {len(df)} papers in {time.time()-t:.0f}s | "
              f"with reviews: {(df.n_reviews > 0).sum()} | accepted: {df.accepted.sum()} | "
              f"with authors: {(df.n_authors > 0).sum()}")
