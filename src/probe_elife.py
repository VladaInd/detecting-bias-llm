import json
from pathlib import Path

import requests

API = "https://api.elifesciences.org"
OUT = Path("data/raw/elife_probe")
OUT.mkdir(parents=True, exist_ok=True)
RES = Path("results")
RES.mkdir(exist_ok=True)
lines = []

def get(url, **params):
    r = requests.get(url, params=params, timeout=30,
                     headers={"User-Agent": "VSE master thesis (research on peer review)"})
    lines.append(f"GET {r.url} -> {r.status_code} ({r.headers.get('Content-Type')})")
    return r.json() if r.ok else None


def keys_of(obj, prefix="", depth=0):
    out = []
    if isinstance(obj, dict) and depth < 4:
        for k, v in obj.items():
            out.append(prefix + k)
            out += keys_of(v, prefix + k + ".", depth + 1)
    elif isinstance(obj, list) and obj and depth < 4:
        out += keys_of(obj[0], prefix + "[0].", depth + 1)
    return out


def find(obj, words, path=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if any(w in k.lower() for w in words):
                hits.append((p, json.dumps(v, ensure_ascii=False)[:200]))
            hits += find(v, words, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:3]):
            hits += find(v, words, f"{path}[{i}]")
    return hits


def report(name, data):
    if data is None:
        lines.append(f"{name}: no data")
        return
    (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    lines.append(f"\n===== {name} =====")
    lines.append("keys: " + ", ".join(sorted(set(keys_of(data)))[:150]))
    for p, v in find(data, ["assessment", "significance", "strength", "affiliation", "author", "subject"])[:40]:
        lines.append(f"  {p}: {v}")


lst = get(f"{API}/reviewed-preprints", **{"per-page": 5, "page": 1})
report("reviewed_preprints_list", lst)
first = (lst or {}).get("items", [{}])[0]
rp_id = first.get("id")
lines.append(f"\ntotal reviewed preprints: {(lst or {}).get('total')} | first id: {rp_id}")

if rp_id:
    report("reviewed_preprint_detail", get(f"{API}/reviewed-preprints/{rp_id}"))
    report("article_detail", get(f"{API}/articles/{rp_id}"))
    report("epp_preprint", get(f"https://prod--epp.elifesciences.org/api/preprints/{rp_id}"))

text = "\n".join(lines)
print(text)
(RES / "elife_probe.txt").write_text(text, encoding="utf-8")
print("\nsaved: results/elife_probe.txt and raw JSON in data/raw/elife_probe/")
