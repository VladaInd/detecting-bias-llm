"""Link SciPost reports written by the same signed referee."""
import hashlib
import json
import secrets
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from download_scipost import API, get, name_of, version_nr

OUT = Path("data/processed/scipost_referees.csv")
SALT = Path("data/raw/.reviewer_salt")


def read_salt():
    if not SALT.exists():
        SALT.parent.mkdir(parents=True, exist_ok=True)
        SALT.write_text(secrets.token_hex(16))
    return SALT.read_text().strip()


def referee_id(author, salt):
    if author is None or "anonym" in json.dumps(author).lower():
        return None
    name = " ".join(str(name_of(author)).lower().split())
    if not name or name == "none":
        return None
    return hashlib.sha256((salt + name).encode()).hexdigest()[:12]


def main():
    salt, rows, kinds = read_salt(), [], Counter()
    url, page = API, 1
    while url:
        data = get(url)
        if data is None:
            sys.exit(f"stopped at page {page}, nothing saved; run it again later")
        for s in data.get("results", []):
            ident = (s.get("preprint") or {}).get("identifier_w_vn_nr") or s.get("identifier")
            for r in s.get("reports") or []:
                kinds["has author field" if "author" in r else "no author field"] += 1
                rows.append({"thread": s.get("thread_hash"), "identifier": ident,
                             "version": version_nr(ident), "report_nr": r.get("report_nr"),
                             "referee_pid": referee_id(r.get("author"), salt)})
        if page == 1 and rows and not kinds["has author field"]:
            sys.exit("STOP: the API list does not contain the referee field.")
        if page % 20 == 0:
            print(f"page {page}: {len(rows)} reports", flush=True)
        url, page = data.get("next"), page + 1
        time.sleep(0.3)

    d = pd.DataFrame(rows).drop_duplicates(["identifier", "report_nr"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    signed = d.dropna(subset=["referee_pid"])
    papers = signed.groupby("referee_pid")["thread"].nunique()
    print("\nreports:                ", len(d), dict(kinds))
    print(f"signed:                  {len(signed)} = {len(signed) / max(len(d), 1):.0%}")
    print("different referees:     ", len(papers))
    print("referees with 2+ papers:", (papers >= 2).sum())
    print("saved:", OUT)


if __name__ == "__main__":
    main()
