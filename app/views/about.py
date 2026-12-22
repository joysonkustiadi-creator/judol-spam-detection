"""About page: the problem, how spammers disguise comments, the pipeline and the data.

Every number here is read from files committed in the repo (logs/, results/), so the page stays
in step when the data is refreshed. No comment text is shown: the disguise examples are invented.
"""
import random
import re

import pandas as pd
import streamlit as st

from shared import LOGS, normalize
from src.models.common import _cyrillic, _fullwidth, _leet, _spaced, _styled, _zero_width


@st.cache_data
def split_table():
    """The split table from logs/split_summary.md (aggregate counts only)."""
    lines = (LOGS / "split_summary.md").read_text(encoding="utf-8").splitlines()
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines if ln.startswith("|")]
    df = pd.DataFrame(rows[2:], columns=rows[0])
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c])
    return df


@st.cache_data
def collection_stats():
    log = pd.read_csv(LOGS / "collection_log.csv")
    log = log[log["status"] == "ok"]
    return log["video_id"].nunique(), int(log["n_comments"].sum())


@st.cache_data
def pilot_kappa():
    for f in sorted(LOGS.glob("pilot_*_summary.md")):
        m = re.search(r"kappa, spam vs legit[^:]*:\s*([\d.]+)", f.read_text(encoding="utf-8"))
        if m:
            return float(m.group(1))
    return None


def disguise_examples():
    """Run the same disguise functions used for augmentation (experiment E2) on an invented phrase."""
    random.seed(3)
    word = "gacor"
    rows = [
        ("Styled Unicode letters", _styled, "Bold / italic letters from the maths block of Unicode."),
        ("Full-width letters", _fullwidth, "Wide letters from East Asian typography."),
        ("Digits as letters", _leet, "0 for o, 4 for a, 1 for i ..."),
        ("Symbols and spacing", _spaced, "Separators between letters break up the word."),
        ("Lookalike letters", _cyrillic, "Cyrillic а, с, о look the same as Latin a, c, o."),
        ("Invisible characters", _zero_width, "A zero-width space hides inside the word."),
    ]
    out = []
    for name, fn, how in rows:
        disguised = fn(word)
        shown = disguised.replace("\u200b", "\u2423")   # make the invisible character visible
        out.append({"Technique": name, "How it works": how, "Disguised": f"slot {shown}",
                    "Fixed by normalization": normalize(disguised) == word})
    return pd.DataFrame(out)


st.header("About the project")
st.markdown(
    "Comment sections of popular Indonesian YouTube videos are flooded with **judol** spam: "
    "comments that advertise online gambling sites (*judi online*). Spammers disguise the site "
    "names and gambling words so that keyword filters miss them, and there are far too many "
    "comments to check by hand. **Spot the Slot** ranks comments by how likely they are to be "
    "judol spam, so a human moderator can review the riskiest ones first.")

splits = split_table()
videos, collected = collection_stats()
kappa = pilot_kappa()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Comments collected", f"{collected:,}", help="Top-level comments fetched with the YouTube Data API.")
c2.metric("Videos", f"{videos:,}")
c3.metric("Labeled comments", f"{int(splits['Rows'].sum()):,}",
          help="Across all splits, including the public Santika et al. (2025) data in train.")
if kappa:
    c4.metric("Annotator agreement", f"κ = {kappa:.3f}",
              help="Cohen's kappa between the two annotators on the pilot batch (spam vs legit). "
                   "0.8 or more counts as strong agreement.")

st.subheader("How spammers disguise their comments")
st.markdown(
    "The same word, *gacor* (slang for a slot machine that \"pays out often\"), disguised with each "
    "technique. The examples are generated live by the disguise functions used in experiment E2. "
    "**Normalization** (NFKC, experiment E3) folds some disguises back to plain text before the "
    "model sees them, but not all of them.")
st.dataframe(
    disguise_examples(), hide_index=True,
    column_config={
        "Disguised": st.column_config.TextColumn("Example", width="medium"),
        "How it works": st.column_config.TextColumn(width="large"),
        "Fixed by normalization": st.column_config.CheckboxColumn(),
    })
st.caption("␣ marks where the invisible character sits; on screen it shows nothing at all.")

st.subheader("Pipeline")
st.graphviz_chart(f"""
digraph {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.25;
  node [shape=box, style="rounded,filled", fillcolor="#eef1f6", color="#9aa5b1",
        fontname="Helvetica", fontsize=11, fontcolor="#31333f", margin="0.15,0.08"];
  edge [color="#9aa5b1", arrowsize=0.7];
  collect  [label="1. Collect\\nYouTube Data API\\n{videos} videos"];
  anon     [label="2. Anonymize\\nusernames hashed,\\nmentions and phones masked"];
  pool     [label="3. Pick candidates\\nrule-based signals\\n(never decide the label)"];
  label    [label="4. Human labeling\\ntwo annotators\\n{'κ = %.2f' % kappa if kappa else ''}"];
  split    [label="5. Dataset and splits\\n+ Santika et al. (2025)\\nunseen sites, other videos"];
  train    [label="6. Train and evaluate\\nTF-IDF + LR, char-CNN,\\nIndoBERT (E1-E4)"];
  app      [label="7. This app\\nhuman makes\\nthe final call", fillcolor="#d6f5ec", color="#00b894"];
  collect -> anon -> pool -> label -> split -> train -> app;
}}
""", width="stretch")

st.subheader("Data splits")
st.markdown(
    "Besides the usual test set, two extra sets check whether the model generalizes:\n"
    "- **Unseen sites** (`test_heldout_site`): spam for gambling sites that never appear in "
    "training, so the model cannot just memorize brand names. All of it is spam, so only recall "
    "is measured.\n"
    "- **Other videos** (`test_ood`): videos outside Mobile Legends, to see how often normal "
    "comments on other topics are flagged by mistake.")
st.dataframe(splits, hide_index=True, column_config={
    "Split": st.column_config.TextColumn(width="medium"),
    "From Santika": st.column_config.NumberColumn(help="Rows from the public Santika et al. (2025) dataset"),
})
st.caption("Counts after the latest data refresh (deleted or edited comments removed). "
           "Thresholds are picked on `val` and then frozen.")

st.subheader("Responsible use")
st.markdown(
    "- **A human decides.** The app only ranks and flags; it never deletes or reports a comment.\n"
    "- **Privacy.** Usernames are never stored (only a salted hash); @mentions, channel links "
    "and phone numbers are masked before anything else happens.\n"
    "- **YouTube's 30-day rule.** Comment text is kept out of git and refreshed or deleted "
    "within 30 days; comments fetched in this app live in memory only.\n"
    "- **No promotion.** Links found in comments are never opened, and real gambling site names "
    "are masked in the report; the examples on these pages are invented.\n"
    "- **Public data, cited.** The Santika et al. (2025) dataset is CC BY 4.0 "
    "([DOI 10.5281/zenodo.15424844](https://doi.org/10.5281/zenodo.15424844)) and is not "
    "redistributed here.")
