"""One prestige measure and one interdisciplinarity measure for eLife, SciPost and F1000.

Why: "top 50 by number of papers in the same journal" measures activity in that
journal, not prestige (in F1000 the top institutions are those with national
publishing programmes). Here prestige comes from OpenAlex, the same way for all
three datasets; the old journal-based measure stays as a robustness check.
(ICLR keeps CSRankings.)

Usage (from the project root, folder thesis-bias):
    export OPENALEX_MAILTO="indv00@vse.cz"
    python src/prestige_openalex.py topics         # topics for eLife + SciPost papers (F1000 already has them), resumable
    python src/prestige_openalex.py institutions   # h-index etc. of every institution in the data + global top list
    python src/prestige_openalex.py build          # adds columns, writes *_final.csv

Inputs : data/processed/elife_all_ror.csv, scipost_all_oa.csv, f1000_papers_oa.csv
         data/raw/nlpeer/openalex_f1000_cache.jsonl (F1000 topics)
Outputs: data/processed/elife_final.csv, scipost_final.csv, f1000_final.csv
         results/prestige_interdisc_summary.txt

New columns
  inst_h_first, inst_h_last   h-index of the institution (OpenAlex summary_stats)
  prestige_h                  max of the two (continuous; use log1p in models)
  top50_global, top100_global first or last author at one of the 50/100 institutions
                              with the highest h-index worldwide (education, facility,
                              government, nonprofit, healthcare; companies excluded)
  n_fields_strong             fields among topics with score >= STRONG (diagnostic)
  n_fields_all                distinct OpenAlex fields among the paper's (up to 3) topics
  other_field_share           share of topic score outside the primary topic's field
  interdisc_any               1 if n_fields_all >= 2 (broad)
  interdisc_strict            1 if other_field_share >= OTHER_MIN (main measure)
Caveat (write in Limitations): h-index is today's value, not the value at submission.
"""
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

PROC = Path("data/processed")
RAW = Path("data/raw")
TOPIC_CACHE = RAW / "openalex_topics_cache.jsonl"
INST_CACHE = RAW / "openalex_institutions.jsonl"
GLOBAL_TOP = RAW / "openalex_global_top.json"
F1000_CACHE = RAW / "nlpeer/openalex_f1000_cache.jsonl"
API = "https://api.openalex.org"
WORKERS, STRONG, OTHER_MIN = 4, 0.5, 0.25
INST_TYPES = "education|facility|government|nonprofit|healthcare"

FILES = {"elife": ("elife_all_ror.csv", "id"),
         "scipost": ("scipost_all_oa.csv", "thread"),
         "f1000": ("f1000_papers_oa.csv", "paper_id")}


# ------------------------------------------------------------------ http ---
def get(url, params=None):
    params = dict(params or {})
    if os.getenv("OPENALEX_MAILTO"):
        params["mailto"] = os.getenv("OPENALEX_MAILTO")
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=60,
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


def read_jsonl(path, key):
    out = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                d = json.loads(line)
                out[d[key]] = d
            except (json.JSONDecodeError, KeyError):
                pass
    return out


def fix_newline(path):
    if path.exists() and path.stat().st_size:
        with path.open("rb") as fb:
            fb.seek(-1, 2)
            if fb.read(1) != b"\n":
                path.open("a").write("\n")


def short_ror(r):
    if not isinstance(r, str) or not r:
        return None
    return r.rstrip("/").split("/")[-1]


# ---------------------------------------------------------------- topics ---
def slim_topics(work):
    return [dict(score=t.get("score"),
                 field=(t.get("field") or {}).get("display_name"),
                 domain=(t.get("domain") or {}).get("display_name"))
            for t in (work or {}).get("topics") or []]


def doi_candidates():
    """{(dataset, key): [doi variants]} for eLife and SciPost."""
    c = {}
    e = pd.read_csv(PROC / FILES["elife"][0], low_memory=False)
    for i in e["id"].astype(str):
        c[("elife", i)] = [f"10.7554/eLife.{i}", f"10.7554/eLife.{i}.1", f"10.7554/eLife.{i}.2"]
    s = pd.read_csv(PROC / FILES["scipost"][0], low_memory=False)
    for t, d in zip(s["thread"], s.get("oa_doi", pd.Series([None] * len(s)))):
        if isinstance(d, str) and d:
            c[("scipost", str(t))] = [d]
    return c


def fetch_topics_one(dois):
    for d in dois:
        w = get(f"{API}/works/doi:{d}")
        if w is None:
            return None, d
        if w:
            return w, d
    return {}, dois[0]


def topics():
    cands = doi_candidates()
    done = read_jsonl(TOPIC_CACHE, "k")
    todo = {k: v for k, v in cands.items() if f"{k[0]}|{k[1]}" not in done}
    print(f"papers: {len(cands)} | cached: {len(done)} | to query: {len(todo)}")
    fix_newline(TOPIC_CACHE)
    with TOPIC_CACHE.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch_topics_one, v): k for k, v in todo.items()}
        for i, fut in enumerate(as_completed(futures), 1):
            k = futures[fut]
            work, used = fut.result()
            if work is None:
                continue
            f.write(json.dumps({"k": f"{k[0]}|{k[1]}", "doi_used": used, "found": bool(work),
                                "topics": slim_topics(work)}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 250 == 0:
                print(f"  {i} / {len(todo)}")
    print(f"done -> {TOPIC_CACHE}")


# ---------------------------------------------------------- institutions ---
def all_rors():
    rors = set()
    for name, (fn, _) in FILES.items():
        df = pd.read_csv(PROC / fn, low_memory=False)
        for col in ("first_ror", "last_ror"):
            rors |= {short_ror(r) for r in df[col].dropna()}
    return {r for r in rors if r}


def slim_inst(i):
    s = i.get("summary_stats") or {}
    return dict(ror=short_ror(i.get("ror")), openalex_id=i.get("id"), name=i.get("display_name"),
                type=i.get("type"), country=i.get("country_code"), works_count=i.get("works_count"),
                h_index=s.get("h_index"), i10_index=s.get("i10_index"),
                mean_citedness_2yr=s.get("2yr_mean_citedness"))


def institutions():
    # 1) global top list by h-index (non-company institution types)
    if not GLOBAL_TOP.exists():
        res = get(f"{API}/institutions", {"filter": f"type:{INST_TYPES}",
                                          "sort": "summary_stats.h_index:desc", "per-page": 200})
        if not res:
            sys.exit("Could not get the global top list, try again.")
        top = [slim_inst(i) for i in res.get("results", [])]
        GLOBAL_TOP.write_text(json.dumps(top, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"global top list: {len(top)} institutions, first: {[t['name'] for t in top[:5]]}")

    # 2) stats for every institution in our data, 50 per request
    need = sorted(all_rors())
    done = read_jsonl(INST_CACHE, "ror")
    todo = [r for r in need if r not in done]
    print(f"institutions in data: {len(need)} | cached: {len(done)} | to query: {len(todo)}")
    fix_newline(INST_CACHE)
    with INST_CACHE.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), 50):
            batch = todo[b:b + 50]
            res = get(f"{API}/institutions", {"filter": "ror:" + "|".join(batch), "per-page": 50})
            if res is None:
                print("  network problem, run again later to continue")
                break
            found = {short_ror(i.get("ror")): i for i in res.get("results", [])}
            for r in batch:
                row = slim_inst(found[r]) if r in found else dict(ror=r, h_index=None)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if (b // 50) % 20 == 0:
                print(f"  {b + len(batch)} / {len(todo)}")
    print(f"done -> {INST_CACHE}")


# ----------------------------------------------------------------- build ---
def n_fields_strong(topic_list):
    if not topic_list:
        return np.nan
    return len({t["field"] for t in topic_list if t.get("field") and (t.get("score") or 0) >= STRONG})


def field_measures(topic_list):
    """(n_fields_all, other_field_share): distinct fields among all topics, and the share of
    topic score that lies outside the field of the primary (first) topic."""
    if not topic_list:
        return np.nan, np.nan
    ts = [t for t in topic_list if t.get("field")]
    if not ts:
        return np.nan, np.nan
    main = ts[0]["field"]
    total = sum((t.get("score") or 0) for t in ts) or np.nan
    other = sum((t.get("score") or 0) for t in ts if t["field"] != main)
    return len({t["field"] for t in ts}), other / total


def build():
    inst = read_jsonl(INST_CACHE, "ror")
    if not inst or not GLOBAL_TOP.exists():
        sys.exit("Run 'institutions' first.")
    h = {r: d.get("h_index") for r, d in inst.items()}
    top = json.loads(GLOBAL_TOP.read_text(encoding="utf-8"))
    top50 = {t["ror"] for t in top[:50] if t.get("ror")}
    top100 = {t["ror"] for t in top[:100] if t.get("ror")}

    tcache = read_jsonl(TOPIC_CACHE, "k")
    f1000_topics = {k: d.get("topics") for k, d in read_jsonl(F1000_CACHE, "paper_id").items()}

    lines = ["Prestige (OpenAlex h-index) and strict interdisciplinarity", "",
             f"global top 50 (first 15): {[t['name'] for t in top[:15]]}", ""]
    for name, (fn, key) in FILES.items():
        df = pd.read_csv(PROC / fn, low_memory=False)
        fr, lr = df.first_ror.map(short_ror), df.last_ror.map(short_ror)
        df["inst_h_first"] = fr.map(h)
        df["inst_h_last"] = lr.map(h)
        df["prestige_h"] = df[["inst_h_first", "inst_h_last"]].max(axis=1)
        has = fr.notna() | lr.notna()
        df["top50_global"] = np.where(has, (fr.isin(top50) | lr.isin(top50)).astype(float), np.nan)
        df["top100_global"] = np.where(has, (fr.isin(top100) | lr.isin(top100)).astype(float), np.nan)

        if name == "f1000":
            tl = df[key].astype(str).map(f1000_topics)
        else:
            tl = df[key].astype(str).map(lambda k: (tcache.get(f"{name}|{k}") or {}).get("topics"))
        df["n_fields_strong"] = tl.map(n_fields_strong)
        fm = tl.map(field_measures)
        df["n_fields_all"] = fm.map(lambda x: x[0])
        df["other_field_share"] = fm.map(lambda x: x[1])
        known = df.n_fields_all.notna()
        df["interdisc_any"] = np.where(known, (df.n_fields_all >= 2).astype(float), np.nan)
        df["interdisc_strict"] = np.where(known, (df.other_field_share >= OTHER_MIN).astype(float), np.nan)

        out = PROC / f"{name}_final.csv"
        df.to_csv(out, index=False)
        sub = df[df.research_journal == 1] if "research_journal" in df else df
        old = "top_hist" if "top_hist" in sub else None
        lines += [
            f"== {name}: {len(df)} papers -> {out}" + (" (stats: research journals)" if name == "scipost" else ""),
            f"   h-index known (first/last): {sub.inst_h_first.notna().mean():.3f} / {sub.inst_h_last.notna().mean():.3f}",
            f"   prestige_h median: {sub.prestige_h.median():.0f} | IQR {sub.prestige_h.quantile(.25):.0f}-{sub.prestige_h.quantile(.75):.0f}",
            f"   top50_global: {sub.top50_global.mean():.3f} | top100_global: {sub.top100_global.mean():.3f}",
            (f"   agreement with old journal-based top_hist (both known): "
             f"{(sub.top50_global == sub.top_hist)[sub.top_hist.notna() & sub.top50_global.notna()].mean():.3f}"
             if old else "   (no journal-based measure)"),
            f"   topics known: {sub.n_fields_strong.notna().mean():.3f}",
            f"   n_fields_strong: {sub.n_fields_strong.value_counts().sort_index().to_dict()}",
            f"   n_fields_all: {sub.n_fields_all.value_counts().sort_index().to_dict()}",
            f"   other_field_share quantiles (25/50/75/90%): "
            f"{sub.other_field_share.quantile([.25, .5, .75, .9]).round(2).tolist()}",
            f"   interdisc_any (>=2 fields among topics): {sub.interdisc_any.mean():.3f} | "
            f"interdisc_strict (other_field_share >= {OTHER_MIN}): {sub.interdisc_strict.mean():.3f}",
            f"   primary fields: {tl.map(lambda x: x[0]['field'] if x else None).value_counts().head(6).to_dict()}",
            f"   most frequent top50_global institutions: "
            f"{pd.concat([fr[sub.index], lr[sub.index]])[pd.concat([fr[sub.index], lr[sub.index]]).isin(top50)].map(lambda r: (inst.get(r) or {}).get('name')).value_counts().head(8).to_dict()}",
            "",
        ]
    text = "\n".join(lines)
    print(text)
    Path("results").mkdir(exist_ok=True)
    Path("results/prestige_interdisc_summary.txt").write_text(text, encoding="utf-8")
    print("saved: results/prestige_interdisc_summary.txt")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"topics": topics, "institutions": institutions, "build": build}.get(
        cmd, lambda: sys.exit("usage: python src/prestige_openalex.py topics | institutions | build"))()
