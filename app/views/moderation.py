"""Moderation page: check one comment, rank a CSV, or scan a YouTube video.

Widget values use persist_state="session" so they survive a visit to another page.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from shared import (EXAMPLES, FLAGGED_COLOR, LABELS, OK_COLOR, available_models, ensure_models,
                    fetch_video_comments, ink, load_model, normalize, red_flags, score_frame,
                    setting, spam_scores, test_metrics)


# ---------------- UI helpers ----------------
def score_gauge(p, thr):
    """Horizontal bar (0 to 100%) filled up to the comment's score, with a marker at the threshold."""
    color = FLAGGED_COLOR if p >= thr else OK_COLOR
    x = alt.X("start:Q", scale=alt.Scale(domain=[0, 1]), axis=None)  # the % is in the metric above
    bar_y = {"y": alt.value(22), "y2": alt.value(40)}   # pixel positions inside the 46 px plot
    track = alt.Chart(pd.DataFrame({"start": [0.0], "end": [1.0]})).mark_bar(
        color="#9aa5b1", opacity=0.3, cornerRadius=4).encode(x=x, x2="end:Q", **bar_y)
    value = alt.Chart(pd.DataFrame({"start": [0.0], "end": [p]})).mark_bar(
        color=color, cornerRadius=4).encode(x=x, x2="end:Q", **bar_y)
    marker = alt.Chart(pd.DataFrame({"t": [thr]}))
    rule = marker.mark_rule(color=ink(), strokeWidth=2).encode(
        x="t:Q", y=alt.value(16), y2=alt.value(46))
    label = marker.mark_text(fontSize=11, color=ink(), baseline="bottom").encode(
        x="t:Q", y=alt.value(14), text=alt.value(f"threshold {thr:.2f}"))
    return (track + value + rule + label).properties(height=46)


def prob_histogram(probs, thr):
    """Distribution of spam probabilities, coloured by flagged / not flagged, threshold line."""
    data = pd.DataFrame({"p": probs})
    data["status"] = np.where(data["p"] >= thr, "Flagged", "Not flagged")
    bars = alt.Chart(data).mark_bar().encode(
        x=alt.X("p:Q", bin=alt.Bin(extent=[0, 1], step=0.05), title="Spam probability"),
        y=alt.Y("count():Q", title="Comments"),
        color=alt.Color("status:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Flagged", "Not flagged"],
                                        range=[FLAGGED_COLOR, "#9aa5b1"])),
        tooltip=[alt.Tooltip("count():Q", title="Comments"), "status:N"])
    rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(
        color=ink(), strokeDash=[4, 3]).encode(x="t:Q")
    return (bars + rule).properties(height=200)


def render_queue(out, thr, key, file_name=None, hide=()):
    """Summary cards, histogram, filters and the ranked table for a scored DataFrame."""
    flagged = out["spam_probability"] >= thr
    n, total = int(flagged.sum()), len(out)
    c1, c2, c3 = st.columns(3)
    c1.metric("Comments scored", f"{total:,}")
    c2.metric("Flagged for review", f"{n:,}")
    c3.metric("Flag rate", f"{n / total:.1%}")
    st.altair_chart(prob_histogram(out["spam_probability"], thr), width="stretch")

    f1, f2 = st.columns([1, 2], vertical_alignment="center")
    only_flagged = f1.toggle("Show flagged only", key=f"{key}_only", persist_state="session")
    query = f2.text_input("Search comments", key=f"{key}_q", placeholder="Search comments, e.g. gacor",
                          label_visibility="collapsed", persist_state="session")
    view = out[flagged] if only_flagged else out
    if query.strip():
        view = view[view["text"].str.contains(query.strip(), case=False, regex=False)]

    shown = view.drop(columns=list(hide)).assign(
        flag=np.where(view["spam_probability"] >= thr, "🚩 Review", "✅ OK"))
    main_cols = ["flag", "spam_probability", "text", "red_flags"]
    st.dataframe(
        shown, hide_index=True, height=440,
        column_order=main_cols + [c for c in shown.columns if c not in main_cols],
        column_config={
            "flag": st.column_config.TextColumn("Status", width="small"),
            "spam_probability": st.column_config.ProgressColumn(
                "Spam probability", min_value=0.0, max_value=1.0, format="%.3f", width="medium"),
            "text": st.column_config.TextColumn("Comment", width="large"),
            "red_flags": st.column_config.TextColumn("Red flags", width="medium"),
        })
    st.caption(f"Showing {len(view):,} of {total:,} comments, highest spam probability first.")
    if file_name:  # no download for YouTube comments: they are kept in memory only
        st.download_button("Download ranked CSV",
                           out.drop(columns=list(hide)).to_csv(index=False).encode("utf-8"),
                           file_name, "text/csv", key=f"{key}_dl", icon=":material/download:")


def use_example(text):
    st.session_state["comment_input"] = text
    st.session_state["checked_text"] = text


def reset_threshold(key, value):
    st.session_state[key] = value


def store_upload():
    """file_uploader cannot keep its file across pages, so keep the parsed CSV ourselves.
    Runs only when the user uploads or removes a file (not when switching pages)."""
    up = st.session_state.get("csv_upload")
    st.session_state.pop("csv_data", None)
    if up is None:
        return
    try:
        st.session_state["csv_data"] = (up.name, pd.read_csv(up, dtype=str, keep_default_na=False))
    except Exception as e:
        st.session_state["csv_data"] = (up.name, e)


# ---------------- page ----------------
st.caption("Flags comments that promote online gambling (judi online). It ranks comments for a "
           "human moderator; it does not delete anything by itself.")

ensure_models()
models = available_models()
if not models:
    st.error("No trained model found in results/models/. Run `python -m src.models.run_all` first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    name = st.selectbox("Model", models, format_func=lambda m: LABELS[m], key="model",
                        persist_state="session")
    _, default_thr = load_model(name)
    default_thr = float(round(default_thr, 2))
    thr_key = f"thr_{name}"                      # one threshold per model
    st.session_state.setdefault(thr_key, default_thr)
    thr = st.slider("Decision threshold", 0.05, 0.95, step=0.01, key=thr_key, persist_state="session",
                    help="Comments with a spam probability at or above this value are flagged. "
                         "Lower it to catch more spam (more false alarms); raise it to flag only "
                         "very confident cases.")
    st.button(f"Reset to default ({default_thr:.2f})", on_click=reset_threshold,
              args=(thr_key, default_thr), disabled=thr == default_thr,
              icon=":material/restart_alt:")
    st.caption("The default threshold was chosen on the validation set.")

    met = test_metrics(name)
    if met:
        st.divider()
        st.subheader("Test-set performance")
        a, b = st.columns(2)
        a.metric("Precision", f"{met['precision']:.2f}",
                 help="Of the comments it flags, the share that really is spam.")
        b.metric("Recall", f"{met['recall']:.2f}", help="Of all spam comments, the share it flags.")
        a.metric("F1", f"{met['f1']:.2f}", help="Balance of precision and recall.")
        b.metric("New sites", f"{met['held-out-site recall']:.2f}",
                 help="Recall on spam for gambling sites never seen in training.")
        a.metric("False alarms", f"{met['OOD false-alarm rate']:.1%}",
                 help="Share of normal comments flagged on videos outside Mobile Legends (OOD).")
        st.page_link("views/results.py", label="Compare all models", icon=":material/arrow_forward:")

    with st.expander("Known weak spots", icon=":material/warning:"):
        st.markdown("- A site name with no gambling words around it (for example a styled brand "
                    "inside a normal-looking comment).\n"
                    "- Fan calls to action such as *'streaming yuk, kencengin 1M'*.\n\n"
                    "Always review flagged comments manually.")

tab1, tab2, tab3 = st.tabs([":material/search: Check one comment",
                            ":material/table_view: Moderation queue (CSV)",
                            ":material/smart_display: Scan a YouTube video"])

with tab1:
    st.caption("Paste a comment, or try one of the invented examples:")
    for col, (label, example) in zip(st.columns(len(EXAMPLES) + 2)[:len(EXAMPLES)], EXAMPLES.items()):
        col.button(label, on_click=use_example, args=(example,), width="stretch")
    text = st.text_area("Comment", key="comment_input", height=110, persist_state="session",
                        placeholder="Paste a YouTube comment here")
    if st.button("Check", type="primary", icon=":material/search:"):
        if text.strip():
            st.session_state["checked_text"] = text
        else:
            st.warning("Paste a comment first.")

    checked = st.session_state.get("checked_text")
    if checked:
        if checked != text:
            st.caption("Showing the result for the last checked comment. Press **Check** to update it.")
        p = float(spam_scores(name, (checked,))[0])
        with st.container(border=True):
            c1, c2 = st.columns([1, 1], gap="large")
            with c1:
                if p >= thr:
                    st.error("**Likely judol spam:** send to review", icon="🚩")
                else:
                    st.success("**Looks legitimate**", icon="✅")
                st.metric("Spam probability", f"{p:.1%}", delta=f"{(p - thr) * 100:+.1f} pts vs threshold",
                          delta_color="inverse")
                st.altair_chart(score_gauge(p, thr), width="stretch")
            with c2:
                st.markdown("**Visible red flags**")
                flags = red_flags(checked)
                st.markdown(" ".join(f":orange-badge[{f}]" for f in flags) if flags
                            else ":gray-badge[None found]")
                st.caption("Rule-based hints to help the moderator; the model's score does not "
                           "come from this list.")
                if normalize(checked) != checked.strip().lower():
                    st.markdown("**Text with fancy characters folded (NFKC)**")
                    st.code(normalize(checked), language=None, wrap_lines=True)

with tab2:
    st.file_uploader("CSV file with a `text` column", type="csv", key="csv_upload",
                     on_change=store_upload)
    if "csv_data" in st.session_state:
        file_name, df = st.session_state["csv_data"]
        if st.session_state.get("csv_upload") is None:   # came back from another page
            st.caption(f"Showing the file you uploaded earlier: **{file_name}**. "
                       "Upload another file to replace it.")
        if isinstance(df, Exception):
            st.error(f"Could not read this file as CSV: {df}")
        elif "text" not in df.columns:
            st.error("The file needs a column named `text`.")
        elif df.empty:
            st.info("The file has no rows.")
        else:
            render_queue(score_frame(df, name, thr), thr, "csv", "moderation_queue.csv")

with tab3:
    key = setting("YOUTUBE_API_KEY")
    if not key:
        st.warning("Add YOUTUBE_API_KEY to .env (local) or to the app's secrets (cloud) to use this tab.")
    with st.form("yt_form", border=False):
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        vid = c1.text_input("YouTube video ID (the part after watch?v=)", key="yt_vid",
                            persist_state="session")
        limit = c2.number_input("Max comments", 50, 1000, 300, 50, key="yt_limit",
                                persist_state="session")
        submitted = st.form_submit_button("Fetch and score", type="primary", disabled=not key,
                                          icon=":material/download:")
    if submitted and vid.strip():
        try:
            with st.spinner("Fetching comments..."):
                st.session_state["yt"] = (vid.strip(), fetch_video_comments(vid.strip(), key, int(limit)))
        except RuntimeError as e:
            st.session_state.pop("yt", None)
            st.error(f"YouTube API error: {e}")
    elif submitted:
        st.warning("Enter a video ID first.")

    if "yt" in st.session_state:
        video, df = st.session_state["yt"]
        if df.empty:
            st.info("No comments returned (comments may be disabled).")
        else:
            st.markdown(f"**Results for video `{video}`** (top-level comments)")
            render_queue(score_frame(df, name, thr), thr, "yt", hide=("comment_id",))
            st.caption("Fetched comments are kept in memory only and are gone when you close the page.")
