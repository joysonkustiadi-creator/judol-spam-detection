"""Models & results page: experiment comparison, bootstrap CI, robustness to disguises, curves.

Everything is parsed from the reports that src.models.analyze writes to results/ (summary.md,
bootstrap.md, error_analysis.md, figures/). They hold aggregate numbers only, no comment text.
"""
import re

import altair as alt
import pandas as pd
import streamlit as st

from shared import FIGURES, RESULTS, family_colors, ink, surface

DEPLOYED = "IndoBERT, normalized text"          # the model the app recommends (best val PR-AUC)
EXPERIMENTS = {
    "Reference": "How far does a classical model get?",
    "Baseline": "Deep learning from scratch (character CNN).",
    "E1": "Does a pretrained Indonesian transformer (IndoBERT) help?",
    "E2": "Does training on synthetic disguises help with unseen disguises?",
    "E3": "Does Unicode normalization help?",
    "E4": "Is our own data needed, or is the public Santika et al. data enough?",
}
METRICS = {   # label -> (column in summary.md, explanation, higher is better)
    "F1": ("Test F1", "Balance of precision and recall on the test set.", True),
    "Precision": ("Test P", "Of the flagged comments, the share that really is spam.", True),
    "Recall": ("Test R", "Of all spam comments, the share that gets flagged.", True),
    "PR-AUC": ("Test PR-AUC", "Quality of the ranking over every threshold, not just the chosen one.", True),
    "Unseen-site recall": ("Held-out-site recall",
                           "Recall on spam for gambling sites never seen in training.", True),
    "False alarms (other videos)": ("OOD FPR",
                                    "Share of normal comments flagged on non-Mobile-Legends videos.",
                                    False),
}
SHORT = {"tfidf_lr": "TF-IDF + LR", "char_cnn": "char-CNN", "char_cnn_norm": "char-CNN, normalized",
         "indobert_norm": "IndoBERT, normalized", "indobert": "IndoBERT"}
TECHNIQUES = {"none": "No disguise", "styled_unicode": "Styled Unicode", "digit_swap": "Digits as letters",
              "symbols_spacing": "Symbols / spacing"}
SETS = {"test": "Test", "test_heldout_site": "Unseen sites", "test_ood": "Other videos"}


def family(model):
    return "IndoBERT" if model.startswith("IndoBERT") else "char-CNN" if model.startswith("char-CNN") \
        else "TF-IDF + LR"


def mean_std(cell):
    m = re.match(r"\s*([\d.,]+)(?:\s*±\s*([\d.]+))?", cell)
    return float(m.group(1).replace(",", "")), float(m.group(2) or 0)


def pipe_rows(lines):
    return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]


# ---------------- parsing ----------------
@st.cache_data
def experiments():
    lines = (RESULTS / "summary.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("|"))
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    rows = pipe_rows(lines[start:end])
    df = pd.DataFrame(rows[2:], columns=rows[0])
    df["family"] = df["Model"].map(family)
    df["label"] = df["Exp"] + ": " + df["Model"] + df["Model"].map(lambda m: "  ★" if m == DEPLOYED else "")
    return df


@st.cache_data
def bootstrap():
    text = (RESULTS / "bootstrap.md").read_text(encoding="utf-8")
    models = pd.DataFrame(
        [(SHORT.get(m, m), float(f), float(lo), float(hi)) for m, f, lo, hi in
         re.findall(r"^- (\w+): ([\d.]+) \(95% CI ([\d.]+) to ([\d.]+)\)", text, re.M)],
        columns=["model", "f1", "lo", "hi"])
    diffs = [(SHORT.get(a, a), SHORT.get(b, b), float(lo), float(hi), float(share)) for a, b, lo, hi, share in
             re.findall(r"^- difference (\w+) - (\w+): 95% CI (-?[\d.]+) to (-?[\d.]+); "
                        r"share of resamples <= 0: ([\d.]+)", text, re.M)]
    return models, diffs


@st.cache_data
def robustness():
    """Recall by disguise technique, per model and evaluation set, from error_analysis.md."""
    rows, model, eval_set, table = [], None, None, []
    for ln in (RESULTS / "error_analysis.md").read_text(encoding="utf-8").splitlines() + [""]:
        if ln.startswith("|"):
            table.append(ln)
            continue
        if table:   # a table just ended
            for r in pipe_rows(table)[2:]:
                rows.append({"model": SHORT.get(model, model), "set": SETS.get(eval_set, eval_set),
                             "technique": TECHNIQUES.get(r[0], r[0]), "spam": int(r[1]),
                             "missed": int(r[2]), "recall": float(r[3])})
            table = []
        if m := re.match(r"## (\w+) \(threshold", ln):
            model = m.group(1)
        elif m := re.match(r"\*\*(\w+)\*\*:", ln):
            eval_set = m.group(1)
    return pd.DataFrame(rows)


@st.cache_data
def test_spam_count():
    m = re.search(r"\*\*test\*\*: \d+ missed spam of (\d+)",
                  (RESULTS / "error_analysis.md").read_text(encoding="utf-8"))
    return int(m.group(1)) if m else None


@st.cache_data
def cpu_latency():
    f = RESULTS / "indobert_norm_cpu_latency.txt"
    m = re.search(r"([\d.]+) ms per comment", f.read_text()) if f.exists() else None
    return float(m.group(1)) if m else None


# ---------------- charts ----------------
def metric_chart(df, metric):
    col, _, higher = METRICS[metric]
    d = df[["label", "family", "Exp", "Model"]].copy()
    d[["mean", "std"]] = df[col].map(mean_std).tolist()
    d["lo"], d["hi"] = d["mean"] - d["std"], d["mean"] + d["std"]
    d["value"] = df[col]
    colors = family_colors()
    y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=420, labelFontSize=12))
    if higher:
        scale, axis = alt.Scale(domain=[0, 1]), alt.Axis(values=[i / 10 for i in range(11)], format=".1f")
    else:
        scale, axis = alt.Scale(zero=True, nice=True), alt.Axis(format=".0%", tickCount=8)
    title = metric + (" (higher is better)" if higher else " (lower is better)")
    x = alt.X("mean:Q", title=title, scale=scale, axis=axis)
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, size=16).encode(
        y=y, x=x,
        color=alt.Color("family:N", title="Model family", legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(colors), range=list(colors.values()))),
        tooltip=[alt.Tooltip("Exp:N", title="Experiment"), "Model:N",
                 alt.Tooltip("value:N", title=metric)])
    err = alt.Chart(d[d["std"] > 0]).mark_rule(color=ink(), strokeWidth=1.5).encode(
        y=y, x=alt.X("lo:Q", scale=scale, axis=axis, title=title), x2="hi:Q")
    return (bars + err).properties(height=alt.Step(30))


def bootstrap_chart(models):
    colors = family_colors()
    d = models.assign(family=models["model"].map(family))
    y = alt.Y("model:N", title=None, sort=None, axis=alt.Axis(labelFontSize=12, labelLimit=220))
    lo = min(0.8, float(d["lo"].min()) // 0.05 * 0.05)
    scale = alt.Scale(domain=[lo, 1])
    title = "Test F1 with 95% bootstrap interval"
    x = alt.X("f1:Q", title=title, scale=scale)
    color = alt.Color("family:N", legend=None,
                      scale=alt.Scale(domain=list(colors), range=list(colors.values())))
    tip = [alt.Tooltip("model:N", title="Model"), alt.Tooltip("f1:Q", title="F1", format=".3f"),
           alt.Tooltip("lo:Q", title="CI low", format=".3f"), alt.Tooltip("hi:Q", title="CI high", format=".3f")]
    rule = alt.Chart(d).mark_rule(strokeWidth=3).encode(
        y=y, x=alt.X("lo:Q", scale=scale, title=title), x2="hi:Q", color=color, tooltip=tip)
    dot = alt.Chart(d).mark_circle(size=140, opacity=1, stroke=surface(), strokeWidth=2).encode(
        y=y, x=x, color=color, tooltip=tip)
    return (rule + dot).properties(height=alt.Step(44))


def robustness_chart(d):
    y = alt.Y("technique:N", title=None, sort=list(TECHNIQUES.values()), axis=alt.Axis(labelFontSize=12))
    x = alt.X("model:N", title=None, sort=list(SHORT.values()),
              axis=alt.Axis(labelAngle=0, orient="top", labelLimit=260, labelFontSize=12))
    tip = ["model:N", "technique:N", alt.Tooltip("recall:Q", format=".2f"), "spam:Q", "missed:Q"]
    cells = alt.Chart(d).mark_rect(cornerRadius=4, stroke=surface(), strokeWidth=2).encode(
        x=x, y=y, tooltip=tip,
        color=alt.Color("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1], range=["#cce3fd", "#0f4a96"]),
                        legend=alt.Legend(format=".0%", orient="bottom", direction="horizontal",
                                          gradientLength=220)))
    text = alt.Chart(d.assign(lbl=d["recall"].map("{:.0%}".format) + " (n=" + d["spam"].astype(str) + ")")
                     ).mark_text(fontSize=12).encode(
        x=x, y=y, text="lbl:N", tooltip=tip,
        color=alt.condition(alt.datum.recall > 0.55, alt.value("white"), alt.value("#191919")))
    return (cells + text).properties(height=alt.Step(46))


# ---------------- page ----------------
st.header("Models & results")
st.markdown(
    "Three model families were trained on the same splits: a classical **TF-IDF + logistic "
    "regression** reference, a **character CNN** trained from scratch, and a fine-tuned "
    "**IndoBERT** transformer. Each threshold is picked on the validation set and then frozen. "
    "char-CNN results are the mean ± std over 5 seeds, IndoBERT over 3 seeds.")

exp = experiments()
best = exp[exp["Model"] == DEPLOYED]
if not best.empty:
    b = best.iloc[0]
    st.markdown(f"**Model used in the app: {DEPLOYED}** (best validation PR-AUC)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test F1", b["Test F1"].split("±")[0].strip())
    c2.metric("Unseen-site recall", b["Held-out-site recall"].split("±")[0].strip(),
              help="Spam for gambling sites never seen in training.")
    c3.metric("False alarms, other videos", f"{mean_std(b['OOD FPR'])[0]:.1%}")
    lat = cpu_latency()
    c4.metric("CPU time per comment", f"{lat:.0f} ms" if lat else b["ms/comment"] + " ms",
              help="Batch of 1 on a 2-thread CPU, the setup of the free cloud deployment.")

st.subheader("Compare the experiments")
metric = st.segmented_control("Metric", list(METRICS), default="F1", key="res_metric",
                              persist_state="session", required=True)
st.caption(METRICS[metric][1] + "  Lines show ± 1 std over seeds.  ★ = model used in the app.")
st.altair_chart(metric_chart(exp, metric), width="stretch")

with st.expander("What each experiment asks", icon=":material/help:"):
    st.dataframe(pd.DataFrame({"Experiment": list(EXPERIMENTS), "Question": list(EXPERIMENTS.values())}),
                 hide_index=True)
with st.expander("All numbers", icon=":material/table:"):
    st.dataframe(exp.drop(columns=["family", "label"]), hide_index=True)
    st.caption("P@50 = precision among the 50 highest-scored test comments. Params = trainable "
               "parameters. ms/comment = inference time measured during the experiments.")

st.subheader("Is IndoBERT really better?")
models, diffs = bootstrap()
if not models.empty:
    left, right = st.columns([3, 2], gap="large")
    left.altair_chart(bootstrap_chart(models), width="stretch")
    with right:
        n_spam = test_spam_count()
        st.markdown(f"The test set has only {n_spam or 'a few dozen'} spam comments, so F1 moves a lot "
                    "with which comments "
                    "happen to be in it. Resampling the test set 2000 times gives an interval for "
                    "each model and for the difference between them:")
        for a, b_, lo, hi, share in diffs:
            verdict = ("the interval includes 0, so the gain is **not statistically clear**"
                       if lo <= 0 <= hi else "the interval excludes 0, so the gain is **clear**")
            st.markdown(f"- **{a} − {b_}**: {lo:+.3f} to {hi:+.3f}; {verdict}.")
        st.caption("Where IndoBERT clearly stands out is recall on spam for unseen sites: pick "
                   "*Unseen-site recall* in the chart above.")

st.subheader("Robustness to disguises")
rob = robustness()
if not rob.empty:
    chosen = st.segmented_control("Evaluation set", [s for s in SETS.values() if s in set(rob["set"])],
                                  default="Test", key="res_set", persist_state="session", required=True)
    st.caption("Recall per disguise technique: the share of disguised spam that is caught. "
               "n = number of spam comments with that disguise; small n means a single comment "
               "moves the number a lot.")
    st.altair_chart(robustness_chart(rob[rob["set"] == chosen]), width="stretch")

st.subheader("Curves")
left, right = st.columns(2, gap="large")
with left:
    if (FIGURES / "pr_curves_test.png").exists():
        st.markdown("**Precision-recall curves, test set**")
        st.image(str(FIGURES / "pr_curves_test.png"), width=520)
with right:
    curves = sorted(p.stem.removeprefix("curve_") for p in FIGURES.glob("curve_*.png"))
    if curves:
        pick = st.selectbox("Training curves", curves, index=curves.index("indobert_norm")
                            if "indobert_norm" in curves else 0, key="res_curve", persist_state="session")
        st.image(str(FIGURES / f"curve_{pick}.png"))
