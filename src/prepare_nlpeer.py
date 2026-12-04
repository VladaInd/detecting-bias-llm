import hashlib
import json
import secrets
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/nlpeer")
OUT = Path("data/processed")
MAX_STR = 120
DROP_WORDS = ("name", "email", "reviewer_id", "signature")  # reviewer identities


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                out.update(flatten(v, key + "."))
            elif isinstance(v, list):
                if v and all(isinstance(x, (str, int, float)) for x in v):
                    joined = "; ".join(map(str, v))
                    if len(joined) <= MAX_STR * 3:  # e.g. keywords, subjects
                        out[key] = joined
                    out[key + ".n"] = len(v)
                else:
                    out[key + ".n"] = len(v)
            elif isinstance(v, str):
                if key.startswith(("scores.", "meta.")) or prefix.startswith(("scores", "meta")):
                    out[key] = v.strip()          # rating labels can be long: keep them
                elif len(v) <= MAX_STR and not key.startswith("report"):
                    out[key] = v
            elif v is not None:
                out[key] = v
    return out


def load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print(f"  ! cannot read {path}: {e}")
        return None


# unpack
def unpack(zips):
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [Path(z) for z in zips]
    while todo:
        z = todo.pop()
        if not z.exists():
            sys.exit(f"Not found: {z}")
        print(f"unpacking {z} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(RAW)
        # zips inside the zip (NLPeer ships one zip per dataset)
        for inner in RAW.rglob("*.zip"):
            if inner.resolve() != z.resolve():
                target_done = inner.with_suffix(".unpacked")
                if not target_done.exists():
                    with zipfile.ZipFile(inner) as zf:
                        zf.extractall(inner.parent)
                    target_done.touch()
                    print(f"  unpacked inner {inner.name}")
    print(f"done -> {RAW}. Next: python src/inspect_nlpeer.py {RAW}")


# build
def find_datasets(top):
    return sorted(d for d in [top, *top.rglob("*")]
                  if d.is_dir() and (d / "data").is_dir() and d.name != "data")


def reviews_list(obj):
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("reviews", "data", "items"):
            if isinstance(obj.get(k), list):
                return obj[k]
        return [obj]
    return []


def build(top):
    top = Path(top)
    datasets = find_datasets(top)
    if not datasets:
        sys.exit(f"No '<DATASET>/data' folders under {top}. Run 'unpack' first.")
    review_rows, paper_rows, summary = [], [], []

    for ds in datasets:
        n_pap = n_ver = n_rev = 0
        for p in sorted(x for x in (ds / "data").iterdir() if x.is_dir()):
            n_pap += 1
            pmeta = flatten(load(p / "meta.json") or {}) if (p / "meta.json").exists() else {}
            versions = sorted(v for v in p.iterdir() if v.is_dir())
            for v in versions:
                n_ver += 1
                vmeta = flatten(load(v / "meta.json") or {}) if (v / "meta.json").exists() else {}
                revs = reviews_list(load(v / "reviews.json")) if (v / "reviews.json").exists() else []
                paper_rows.append({
                    "dataset": ds.name, "paper_id": p.name, "version": v.name,
                    "n_versions": len(versions), "n_reviews": len(revs),
                    "has_paper_text": any(v.glob("paper.*")),
                    **{f"paper.{k}": val for k, val in pmeta.items()},
                    **{f"ver.{k}": val for k, val in vmeta.items()},
                })
                for i, r in enumerate(revs):
                    n_rev += 1
                    flat = flatten(r) if isinstance(r, dict) else {}
                    review_rows.append({
                        "dataset": ds.name, "paper_id": p.name, "version": v.name,
                        "review_no": i, **flat,
                    })
        summary.append((ds.name, n_pap, n_ver, n_rev))

    rev = pd.DataFrame(review_rows)
    pap = pd.DataFrame(paper_rows)

    salt_file = Path("data/raw/.reviewer_salt")
    if not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16))
    salt = salt_file.read_text().strip()
    if "reviewer" in rev.columns:
        rev["reviewer_pid"] = rev["reviewer"].map(
            lambda n: hashlib.sha256((salt + str(n).strip().lower()).encode()).hexdigest()[:12]
            if pd.notna(n) else None)

    drop = [c for c in rev.columns
            if (any(w in c.lower() for w in DROP_WORDS) or c == "reviewer" or c.startswith("report."))]
    rev = rev.drop(columns=drop)


    for c in [c for c in rev.columns if c.startswith(("scores.", "meta."))]:
        if rev[c].dtype == object:
            num = pd.to_numeric(rev[c].astype(str).str.extract(r"^\s*(\d+(?:\.\d+)?)")[0],
                                errors="coerce")
            if num.notna().sum() >= 30:  # e.g. ARR/COLING/ACL scores; F1000 labels stay text
                rev[c + "_num"] = num

    OUT.mkdir(parents=True, exist_ok=True)
    rev.to_csv(OUT / "nlpeer_reviews.csv", index=False)
    pap.to_csv(OUT / "nlpeer_papers.csv", index=False)


    lines = [f"NLPeer build from {top.resolve()}",
             f"dropped identity columns: {drop}", ""]
    for name, a, b, c in summary:
        lines.append(f"{name}: papers {a}, paper-versions {b}, reviews {c}")
        sub = rev[rev.dataset == name].dropna(axis=1, how="all")
        num = [col for col in sub.columns
               if col not in ("review_no",) and pd.to_numeric(sub[col], errors="coerce").notna().mean() > 0.5]
        for col in num:
            vals = pd.to_numeric(sub[col], errors="coerce")
            lines.append(f"    {col:45s} n={vals.notna().sum():6d}  "
                         f"mean={vals.mean():.2f}  min={vals.min():g}  max={vals.max():g}")
        cat = [col for col in sub.columns if col not in num and sub[col].nunique() <= 12
               and col not in ("dataset", "paper_id", "version")]
        for col in cat:
            lines.append(f"    {col:45s} {dict(Counter(sub[col].dropna()).most_common(8))}")
        vers = pap[pap.dataset == name]["n_versions"].value_counts().sort_index().to_dict()
        lines.append(f"    papers by number of versions: {vers}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    Path("results").mkdir(exist_ok=True)
    Path("results/nlpeer_summary.txt").write_text(text, encoding="utf-8")
    print(f"saved: {OUT/'nlpeer_reviews.csv'} ({len(rev)} rows), "
          f"{OUT/'nlpeer_papers.csv'} ({len(pap)} rows), results/nlpeer_summary.txt")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("unpack", "build"):
        sys.exit(__doc__)
    if sys.argv[1] == "unpack":
        unpack(sys.argv[2:])
    else:
        build(sys.argv[2])