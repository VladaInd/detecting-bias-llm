import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

PROC = Path("data/processed")
OUT = Path("results/figures")

FILES = {
    "ICLR": PROC / "iclr_all.csv",
    "eLife": PROC / "elife_final.csv",
    "SciPost": PROC / "scipost_final.csv",
    "F1000": PROC / "f1000_final.csv",
}
SCIPOST_REPORTS = PROC / "scipost_reports.csv"
NLPEER_REVIEWS = PROC / "nlpeer_reviews.csv"

EXPECTED = {"ICLR": 42253, "eLife": 4938, "SciPost": 3526, "F1000": 4951}
COLORS = {"ICLR": "#2780E3", "eLife": "#F37335", "SciPost": "#00B894", "F1000": "#F2A900"}

ELIFE_ORDER = ["inadequate", "incomplete", "solid", "convincing", "compelling", "exceptional"]
SP_LABELS = ["poor", "low", "ok", "good", "high", "top"]
F1_ORDER = ["not approved", "with reservations", "approved"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
})


def read(path):
    if not path.exists():
        sys.exit(f"File not found: {path} (run from the thesis-bias folder)")
    return pd.read_csv(path, low_memory=False)


def find(df, names, path, required=True):
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    if required:
        sys.exit(f"\nNone of {names} in {path}\nColumns: {list(df.columns)}")
    return None


def version_is_1(s):
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)")[0], errors="coerce") == 1


def truthy(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "1.0"])


# ------------------------------------------------------------------ cleaning
def clean_iclr(df):
    path = FILES["ICLR"]
    w = find(df, ["withdrawn", "is_withdrawn"], path, required=False)
    if w:
        df = df[~truthy(df[w])]
    nr = find(df, ["n_reviews", "num_reviews"], path)
    return df[pd.to_numeric(df[nr], errors="coerce").fillna(0) > 0]


def clean_scipost(df):
    path = FILES["SciPost"]
    j = find(df, ["journal", "journal_name", "submitted_to"], path, required=False)
    if j:
        js = df[j].astype(str).str.lower()
        df = df[js.str.contains("physics") & ~js.str.contains("proceedings|lecture|codebases|selections|astronomy|chemistry")]
    t = find(df, ["thread", "thread_id", "thread_hash", "preprint_id", "arxiv_id", "id"], path, required=False)
    if t:
        df = df.drop_duplicates(subset=[t])
    return df


def load_papers():
    papers = {}
    for name, path in FILES.items():
        df = read(path)
        if name == "ICLR":
            df = clean_iclr(df)
        elif name == "SciPost":
            df = clean_scipost(df)
        papers[name] = df
        flag = "" if len(df) == EXPECTED[name] else f"   <-- thesis says {EXPECTED[name]:,}"
        print(f"{name:8s} {len(df):7,} papers{flag}")
        if name == "SciPost" and flag:
            print("   SciPost columns:", list(df.columns))
    return papers


# ------------------------------------------------------------------ figures
def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / name)


def fig_papers_per_year(papers):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (name, df) in zip(axes, papers.items()):
        y = pd.to_numeric(df[find(df, ["year", "conf_year", "submission_year"], FILES[name])],
                          errors="coerce").dropna().astype(int)
        if name == "eLife":
            y = y[y >= 2023]
        c = y.value_counts().sort_index()
        ax.bar(c.index, c.values, color=COLORS[name], width=0.7)
        ax.set_title(name, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.tick_params(axis="x", rotation=90)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Papers")
    fig.tight_layout()
    save(fig, "fig_papers_per_year.png")


def pct(values, order):
    c = values.value_counts().reindex(order, fill_value=0)
    return 100 * c / max(c.sum(), 1)


def verdict(v):
    v = str(v).strip().lower().replace("_", " ").replace("-", " ")
    if "reserv" in v:
        return "with reservations"
    if "reject" in v or "not approv" in v:
        return "not approved"
    if "approv" in v:
        return "approved"
    return None


def fig_outcomes(papers):
    panels = []

    iclr = papers["ICLR"]
    r = find(iclr, ["rating_mean", "mean_rating", "avg_rating", "rating_avg", "score_mean", "mean_score"], FILES["ICLR"])
    rv = pd.to_numeric(iclr[r], errors="coerce").dropna().round().astype(int)
    panels.append(("ICLR", "Mean reviewer rating (rounded)", pct(rv, list(range(11))), [str(i) for i in range(11)]))

    el = papers["eLife"]
    s = el[find(el, ["strength_v1"], FILES["eLife"])].astype(str).str.lower().str.strip()
    panels.append(("eLife", "Strength of evidence, version 1", pct(s, ELIFE_ORDER), ELIFE_ORDER))

    sp = read(SCIPOST_REPORTS)
    ver = find(sp, ["version", "round", "submission_version", "version_number"], SCIPOST_REPORTS)
    sp = sp[version_is_1(sp[ver])]
    v = sp[find(sp, ["validity", "rating_validity", "validity_rating"], SCIPOST_REPORTS)]
    if v.dtype == object:
        v = v.astype(str).str.lower().str.strip().map({l: i + 1 for i, l in enumerate(SP_LABELS)})
    v = pd.to_numeric(v, errors="coerce").dropna().astype(int)
    panels.append(("SciPost", "Validity rating, version 1 (per report)", pct(v, [1, 2, 3, 4, 5, 6]), SP_LABELS))

    nl = read(NLPEER_REVIEWS)
    f1 = nl[nl["dataset"].astype(str).str.lower().str.contains("f1000")]
    f1 = f1[version_is_1(f1["version"])]
    vd = f1["scores.overall"].map(verdict)
    if vd.isna().all():
        sys.exit(f"\nF1000 verdict values not recognised."
                 f"\n  dataset values: {nl['dataset'].value_counts().to_dict()}"
                 f"\n  version values: {nl['version'].astype(str).value_counts().head(8).to_dict()}"
                 f"\n  overall values: {nl['scores.overall'].astype(str).value_counts().head(10).to_dict()}")
    panels.append(("F1000", "Reviewer verdict, version 1", pct(vd.dropna(), F1_ORDER), F1_ORDER))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, (name, sub, p, labels) in zip(axes, panels):
        ax.bar(range(len(p)), p.values, color=COLORS[name], width=0.7)
        ax.set_xticks(range(len(p)), labels, rotation=45, ha="right")
        ax.set_title(f"{name}\n{sub}", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share (%)")
    fig.tight_layout()
    save(fig, "fig_outcomes.png")


ENGLISH_COUNTRIES = {
    "us", "usa", "united states", "united states of america", "gb", "uk", "united kingdom",
    "ca", "canada", "au", "australia", "nz", "new zealand", "ie", "ireland", "in", "india",
    "sg", "singapore", "za", "south africa", "ng", "nigeria", "ke", "kenya", "gh", "ghana",
    "pk", "pakistan", "ph", "philippines", "mt", "malta", "jm", "jamaica", "ug", "uganda",
    "tz", "tanzania", "zw", "zimbabwe", "zm", "zambia", "bw", "botswana", "rw", "rwanda",
    "cm", "cameroon", "et", "ethiopia", "mw", "malawi", "na", "namibia", "lk", "sri lanka",
    "hk", "hong kong", "cy", "cyprus", "fj", "fiji", "tt", "trinidad and tobago",
    "bd", "bangladesh", "my", "malaysia", "sd", "sudan", "ls", "lesotho", "sz", "eswatini",
    "sl", "sierra leone", "lr", "liberia", "gm", "gambia", "pg", "papua new guinea",
}


def english_col(df, name):
    c = find(df, ["last_english", "english_official", "english"], FILES[name], required=False)
    if c:
        return df[c]
    lc = find(df, ["last_country"], FILES[name])
    known = df[lc].notna() & (df[lc].astype(str).str.strip() != "")
    out = df[lc].astype(str).str.strip().str.lower().isin(ENGLISH_COUNTRIES)
    return out.where(known)


def share(series):
    return 100 * truthy(series[series.notna()]).mean()


def fig_attributes(papers):
    top_names = ["eLife", "SciPost", "F1000"]
    eng_names = ["ICLR", "eLife", "SciPost", "F1000"]
    top = [share(papers[n][find(papers[n], ["top50_global", "top50"], FILES[n])]) for n in top_names]
    eng = [share(english_col(papers[n], n)) for n in eng_names]
    print("top-50 :", dict(zip(top_names, [round(x) for x in top])), " thesis: 25 / 21 / 13")
    print("English:", dict(zip(eng_names, [round(x) for x in eng])), " thesis: 56 / 53 / 34 / 49")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, gridspec_kw={"width_ratios": [3, 4]})
    for ax, names, vals, title in [(axes[0], top_names, top, "Top-50 institution"),
                                   (axes[1], eng_names, eng, "English-speaking country")]:
        bars = ax.bar(names, vals, color=[COLORS[n] for n in names], width=0.6)
        ax.bar_label(bars, fmt="%.0f%%", padding=2)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of papers (%)")
    axes[0].set_ylim(0, max(top + eng) * 1.2)
    fig.tight_layout()
    save(fig, "fig_attributes.png")


def inspect():
    for p in list(FILES.values()) + [SCIPOST_REPORTS, NLPEER_REVIEWS]:
        print("=" * 70, f"\n{p}")
        print("  ", list(read(p).columns) if p.exists() else "NOT FOUND")


if __name__ == "__main__":
    if "--inspect" in sys.argv:
        inspect()
        sys.exit()
    papers = load_papers()
    for step in (fig_papers_per_year, fig_outcomes, fig_attributes):
        try:
            step(papers)
        except SystemExit as e:
            print(f"\n{step.__name__} not made: {e}\n")