import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

RAW, PROC = Path("data/raw"), Path("data/processed")
PROC.mkdir(parents=True, exist_ok=True)
CSRANKINGS = "https://raw.githubusercontent.com/emeryberger/CSrankings/gh-pages/institutions.csv"

SECOND_LEVEL = {"ac", "edu", "co", "com", "org", "gov", "net", "res"}
TLD_COUNTRY = {"uk": "GB", "cn": "CN", "de": "DE", "fr": "FR", "ca": "CA", "jp": "JP", "kr": "KR",
               "ch": "CH", "nl": "NL", "il": "IL", "sg": "SG", "hk": "HK", "au": "AU", "in": "IN",
               "it": "IT", "es": "ES", "se": "SE", "dk": "DK", "fi": "FI", "at": "AT", "be": "BE",
               "cz": "CZ", "pl": "PL", "ru": "RU", "tw": "TW", "br": "BR", "no": "NO", "ie": "IE",
               "pt": "PT", "gr": "GR", "tr": "TR", "ir": "IR", "nz": "NZ", "edu": "US", "gov": "US"}


def base_domain(d):
    if not isinstance(d, str) or "." not in d:
        return None
    parts = d.lower().strip().strip(".").split(".")
    if len(parts) >= 3 and parts[-2] in SECOND_LEVEL and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def country_from_tld(d):
    if not isinstance(d, str):
        return None
    return TLD_COUNTRY.get(d.rsplit(".", 1)[-1])


def clean_name(n):
    if not isinstance(n, str):
        return None
    parts = [p.strip() for p in n.split(",")]
    if len(parts) == 2 and parts[0] == parts[1]:
        return parts[0]
    return n.strip()


def domain_lookup():
    names, countries = defaultdict(Counter), defaultdict(Counter)


    cache = RAW / "profiles.jsonl"
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            for line in f:
                prof = json.loads(line).get("profile")
                if not prof:
                    continue
                for h in prof.get("content", {}).get("history") or []:
                    inst = h.get("institution") or {}
                    bd = base_domain(inst.get("domain"))
                    if bd and inst.get("name"):
                        names[bd][clean_name(inst["name"])] += 1
                    if bd and inst.get("country"):
                        countries[bd][inst["country"].upper()] += 1

    try:
        cs = pd.read_csv(CSRANKINGS)
        for _, r in cs.iterrows():
            host = str(r["homepage"]).split("//")[-1].split("/")[0]
            bd = base_domain(host)
            if bd:
                names[bd][r["institution"]] += 3
                countries[bd][str(r["countryabbrv"]).upper()] += 3
        print(f"CSRankings: {len(cs)} institutions loaded")
    except Exception as e:
        print(f"CSRankings not loaded ({type(e).__name__}), continuing with profiles only")

    rows = [dict(domain=d,
                 institution=names[d].most_common(1)[0][0] if names[d] else None,
                 country=countries[d].most_common(1)[0][0] if countries[d] else country_from_tld(d),
                 n_profiles=sum(names[d].values()))
            for d in set(names) | set(countries)]
    lk = pd.DataFrame(rows).sort_values("n_profiles", ascending=False)
    lk.to_csv(PROC / "domain_lookup.csv", index=False)
    print(f"domain lookup: {len(lk)} domains")
    return lk.set_index("domain")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, required=True)
    args = ap.parse_args()

    lk = domain_lookup()
    frames = []
    for y in args.years:
        p = pd.read_csv(RAW / f"iclr_{y}_papers.csv")
        a = pd.read_csv(PROC / f"iclr_{y}_affil.csv").drop(columns=["n_authors"])
        df = p.merge(a, on="id", how="left")
        for who in ("first", "last"):
            bd = df[f"{who}_domain"].map(base_domain)
            df[f"{who}_domain"] = bd
            df[f"{who}_inst"] = df[f"{who}_inst"].map(clean_name).fillna(bd.map(lk["institution"]))
            cc = df[f"{who}_country"].astype(object).map(lambda x: x.upper() if isinstance(x, str) else None)
            df[f"{who}_country"] = (cc
                                    .fillna(bd.map(lk["country"])).fillna(bd.map(country_from_tld)))
        frames.append(df)
        print(f"[{y}] {len(df)} papers | first author: institution {df.first_inst.notna().mean():.0%}, "
              f"country {df.first_country.notna().mean():.0%}")

    all_df = pd.concat(frames, ignore_index=True)
    all_df["double_blind"] = all_df.year >= 2018        # ICLR 2017 was single-blind (verify in sources)
    all_df.to_csv(PROC / "iclr_all.csv", index=False)
    print(f"saved data/processed/iclr_all.csv: {len(all_df)} papers")
    print("top countries (first author):", all_df.first_country.value_counts().head(8).to_dict())
