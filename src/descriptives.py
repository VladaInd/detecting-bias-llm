from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROC = Path("data/processed")
OUT = Path("results/descriptives")
OUT.mkdir(parents=True, exist_ok=True)

# one colour per dataset, fixed order (validated categorical palette, slots 1-4)
COLORS = {"ICLR": "#257de0", "eLife": "#f47230", "SciPost": "#00b894", "F1000": "#f2a600"}
ENGLISH_OFFICIAL = {"US", "GB", "UK", "CA", "AU", "NZ", "IE", "IN", "SG", "ZA", "NG", "KE", "GH", "UG",
                    "PK", "PH", "MT", "JM", "RW", "TZ", "ZW", "BW", "ZM", "MW", "CM", "HK"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True})

lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def read(name):
    p = PROC / name
    if not p.exists():
        say(f"! missing {p} - skipped")
        return None
    return pd.read_csv(p, low_memory=False)


def pick(df, *cands):
    for c in cands:
        if df is not None and c in df.columns:
            return c
    return None


def share(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.mean() if s.notna().any() else np.nan


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.0f}\\%"


rows, per_year, outcomes, attrs = [], {}, {}, {}
iclr = read("iclr_all.csv")
if iclr is not None:
    say("== ICLR: columns:", ", ".join(iclr.columns[:60]))
    yc = pick(iclr, "year")
    rc = pick(iclr, "rating_mean", "mean_rating", "avg_rating", "rating")
    dc = pick(iclr, "accepted", "is_accepted")
    wc = pick(iclr, "withdrawn", "is_withdrawn")
    base = iclr
    if wc:
        base = base[~base[wc].astype(str).str.lower().isin(["true", "1"])]
    if rc:
        base = base[pd.to_numeric(base[rc], errors="coerce").notna()]
    nrev = pick(iclr, "n_reviews", "num_reviews")
    say(f"ICLR reviewed papers: {len(base)} | years {int(base[yc].min())}-{int(base[yc].max())}")
    per_year["ICLR"] = base[yc].value_counts().sort_index()
    if rc:
        outcomes["ICLR"] = ("Mean reviewer rating (rounded)",
                            pd.to_numeric(base[rc], errors="coerce").round().astype("Int64").value_counts().sort_index())
    if dc:
        say("ICLR acceptance rate:", round(share(base[dc].astype(str).str.lower().isin(["true", "1"])), 3))
    topc = [c for c in iclr.columns if c.lower().startswith("top")]
    say("ICLR prestige columns found:", topc)
    inst_known = (base.get("first_inst", pd.Series(index=base.index, dtype=object)).notna()
                  | base.get("last_inst", pd.Series(index=base.index, dtype=object)).notna())
    eng = (base["last_country"].map(lambda c: np.nan if not isinstance(c, str) or not c
                                    else float(c.upper() in ENGLISH_OFFICIAL))
           if "last_country" in base else pd.Series(np.nan, index=base.index))
    say("ICLR last_country examples:", base.get("last_country", pd.Series(dtype=object)).value_counts().head(8).to_dict())
    rows.append(dict(name="ICLR", field="Machine learning",
                     years=f"{int(base[yc].min())}--{int(base[yc].max())}", papers=len(base),
                     reviews=int(pd.to_numeric(base[nrev], errors="coerce").sum()) if nrev else np.nan,
                     inst=inst_known.mean(), top=share(base[topc[0]]) if topc else np.nan,
                     eng=share(eng), inter=np.nan))
    attrs["ICLR"] = {"eng": share(eng)}
    if topc:
        attrs["ICLR"]["top"] = share(base[topc[0]])

el = read("elife_final.csv")
if el is not None:
    say("\n== eLife")
    first = el.strength_v1.fillna("").str.split(";").str[0].str.strip().replace("", np.nan)
    order = ["inadequate", "incomplete", "solid", "convincing", "compelling", "exceptional"]
    outcomes["eLife"] = ("Strength of evidence, version 1",
                         first.value_counts().reindex([o for o in order if o in set(first.dropna())]))
    sig = el.significance_v1.fillna("").str.split(";").str[0].str.strip().replace("", np.nan)
    say("significance v1:", sig.value_counts().to_dict())
    say("strength v1:", first.value_counts().to_dict())
    say("versions per preprint:", el.n_versions.value_counts().sort_index().to_dict())
    say("subjects (top 8):", el.subject.value_counts().head(8).to_dict())
    per_year["eLife"] = el.year.value_counts().sort_index()
    known = el.first_ror.notna() | el.last_ror.notna()
    rows.append(dict(name="eLife", field="Biology", years=f"{el.year.min()}--{el.year.max()}",
                     papers=len(el), reviews=int(el.n_reviews.sum()) if "n_reviews" in el else np.nan,
                     inst=known.mean(), top=share(el.top50_global), eng=share(el.last_english),
                     inter=share(el.interdisc_strict)))
    attrs["eLife"] = {"top": share(el.top50_global), "eng": share(el.last_english),
                      "inter": share(el.interdisc_strict)}


sp = read("scipost_final.csv")
rep = read("scipost_reports.csv")
if sp is not None:
    say("\n== SciPost (research journals)")
    sp = sp[sp.research_journal == 1]
    per_year["SciPost"] = sp.year.value_counts().sort_index()
    known = sp.first_ror.notna() | sp.last_ror.notna()
    nrep = len(rep[rep.research_journal == 1]) if rep is not None else np.nan
    rows.append(dict(name="SciPost", field="Physics", years=f"{sp.year.min()}--{sp.year.max()}",
                     papers=len(sp), reviews=nrep, inst=known.mean(), top=share(sp.top50_global),
                     eng=share(sp.last_english), inter=share(sp.interdisc_strict)))
    attrs["SciPost"] = {"top": share(sp.top50_global), "eng": share(sp.last_english),
                        "inter": share(sp.interdisc_strict)}
    say("journals:", sp.journal.value_counts().to_dict())
    if rep is not None:
        r = rep[rep.research_journal == 1]
        first_v = r.groupby("thread").version.transform("min") == r.version
        labels = {1: "poor", 2: "low", 3: "ok", 4: "good", 5: "high", 6: "top"}
        v = r.loc[first_v, "validity"].dropna().astype(int).value_counts().sort_index()
        outcomes["SciPost"] = ("Validity rating, version 1 (per report)", v.rename(index=labels))
        for c in ["validity", "significance", "originality", "clarity", "grammar", "formatting"]:
            s = r.loc[first_v, c]
            say(f"  {c:13s} n={s.notna().sum():5d} mean={s.mean():.2f} sd={s.std():.2f}")
        crit = r.loc[first_v, ["validity", "significance", "originality", "clarity", "grammar"]].dropna()
        say("  Spearman correlations between criteria (first versions, all reports):")
        say(crit.corr(method="spearman").round(2).to_string())


f1 = read("f1000_final.csv")
nrv = read("nlpeer_reviews.csv")
if f1 is not None:
    say("\n== F1000")
    per_year["F1000"] = f1.year.value_counts().sort_index()
    known = f1.first_ror.notna() | f1.last_ror.notna()
    nr = (nrv.dataset == "F1000").sum() if nrv is not None else np.nan
    rows.append(dict(name="F1000", field="Medicine, biology", years=f"{int(f1.year.min())}--{int(f1.year.max())}",
                     papers=len(f1), reviews=nr, inst=known.mean(), top=share(f1.top50_global),
                     eng=share(f1.last_english), inter=share(f1.interdisc_strict)))
    attrs["F1000"] = {"top": share(f1.top50_global), "eng": share(f1.last_english),
                      "inter": share(f1.interdisc_strict)}
    say("primary fields (top 8):", f1.primary_field.value_counts().head(8).to_dict())
    if nrv is not None:
        fv = nrv[(nrv.dataset == "F1000") & (nrv.version == "v1")]
        order = ["reject", "approve-with-reservations", "approve"]
        outcomes["F1000"] = ("Reviewer verdict, version 1",
                             fv["scores.overall"].value_counts().reindex(order).rename(
                                 index={"approve-with-reservations": "approve w/ res."}))
        say("verdicts v1:", fv["scores.overall"].value_counts().to_dict())
        if "reviewer_pid" in nrv:
            f = nrv[nrv.dataset == "F1000"]
            same = f.groupby(["paper_id", "reviewer_pid"]).version.nunique()
            say("reviewer-paper pairs seen in >=2 versions (same reviewer re-reviews):", int((same >= 2).sum()))


if nrv is not None:
    say("\n== NLPeer (other venues)")
    for ds in ["COLING2020", "PeerRead-ACL2017", "PeerRead-CONLL2016", "ARR-22"]:
        d = nrv[nrv.dataset == ds]
        if len(d):
            say(f"  {ds}: {d.paper_id.nunique()} papers, {len(d)} reviews")
    nlp = nrv[nrv.dataset.isin(["COLING2020", "PeerRead-ACL2017", "PeerRead-CONLL2016", "ARR-22"])]
    rows.append(dict(name="NLPeer (COLING, ACL, CoNLL, ARR)", field="NLP", years="2016--2022",
                     papers=nlp.groupby("dataset").paper_id.nunique().sum(), reviews=len(nlp),
                     inst=np.nan, top=np.nan, eng=np.nan, inter=np.nan))

# ---------------------------------------------------------------- table ---
tab = pd.DataFrame(rows)
say("\n== Overview\n" + tab.to_string(index=False))
tex = [r"\begin{table}[!htb]",
       r"\caption{Human review datasets used in this thesis}",
       r"\label{tab:datasets}",
       r"\centering\small",
       r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.2cm}lrrrrrr@{}}",
       r"\toprule",
       r"\textbf{Dataset} & \textbf{Field} & \textbf{Years} & \textbf{Papers} & \textbf{Reviews} & "
       r"\textbf{Inst.} & \textbf{Top 50} & \textbf{Engl.} & \textbf{Interd.} \\",
       r"\midrule"]
for _, t in tab.iterrows():
    rv = "--" if pd.isna(t.reviews) else f"{int(t.reviews):,}".replace(",", "{,}")
    pp = f"{int(t.papers):,}".replace(",", "{,}")
    tex.append(f"{t['name']} & {t.field} & {t.years} & {pp} & {rv} & "
               f"{pct(t.inst)} & {pct(t.top)} & {pct(t.eng)} & {pct(t.inter)} \\\\")
tex += [r"\bottomrule",
        r"\multicolumn{9}{p{14cm}}{\footnotesize\textit{Note:} Inst. = institution of first or last "
        r"author identified; Top 50 = first or last author at one of the 50 institutions with the highest "
        r"OpenAlex h-index (ICLR: CSRankings top 50, reported separately); Engl. = last author in a country with English as an official "
        r"language; Interd. = at least 25\% of the topic weight outside the primary field. SciPost: research "
        r"journals only. Reviews for eLife = public reviews; for SciPost = referee reports.}",
        r"\end{tabular}", r"\end{table}"]
(OUT / "table_datasets.tex").write_text("\n".join(tex), encoding="utf-8")


# -------------------------------------------------------------- figures ---
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1) papers per year: small multiples (very different scales -> no shared y axis)
names = [n for n in COLORS if n in per_year]
if names:
    fig, axes = plt.subplots(1, len(names), figsize=(2.4 * len(names), 2.2))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        s = per_year[n]
        s = s[s.index > 0]
        ax.bar(s.index.astype(int), s.values, color=COLORS[n], width=0.7)
        ax.set_title(n, fontsize=9, color=INK, loc="left")
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Papers")
    fig.tight_layout()
    save(fig, "fig_papers_per_year")

# 2) attribute shares: one panel per attribute, one bar per dataset
if attrs:
    labels = {"top": "Top-50 institution", "eng": "English-speaking country", "inter": "Interdisciplinary (strict)"}
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.4), sharey=True)
    for ax, (k, lab) in zip(axes, labels.items()):
        ds = [n for n in COLORS if n in attrs and not pd.isna(attrs[n].get(k, np.nan))]
        vals = [100 * attrs[n][k] for n in ds]
        ax.bar(ds, vals, color=[COLORS[n] for n in ds], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8, color=INK)
        ax.set_title(lab, fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of papers (%)")
    axes[0].set_ylim(0, 75)
    fig.tight_layout()
    save(fig, "fig_attributes")

# 3) outcome distributions: one panel per dataset (scales differ by venue)
names = [n for n in COLORS if n in outcomes]
if names:
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 2.4))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        title, s = outcomes[n]
        s = s.dropna()
        pct_s = 100 * s / s.sum()
        ax.bar([str(i) for i in s.index], pct_s.values, color=COLORS[n], width=0.7)
        ax.set_title(f"{n}\n{title}", fontsize=8, color=INK, loc="left")
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share (%)")
    fig.tight_layout()
    save(fig, "fig_outcomes")

(OUT / "descriptives.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nsaved to {OUT}/: table_datasets.tex, descriptives.txt, fig_*.pdf/.png")