"""Spot the Slot: judol spam moderation assistant (Streamlit).

Run from the project folder:
    streamlit run app/app.py

This file only sets up the page and the navigation; each page lives in app/views/:
  - moderation.py  The tool itself, in three tabs:
      1. Check one comment  - paste text, see the spam probability and the visible red flags.
      2. Moderation queue   - upload a CSV with a `text` column; comments are ranked by spam
                              probability so a moderator reviews the riskiest ones first.
      3. Scan a video       - enter a YouTube video ID (needs YOUTUBE_API_KEY in .env); the
                              comments are fetched, scored and ranked. Nothing is saved to disk.
  - about.py       The problem, how spammers disguise comments, the pipeline and the data.
  - results.py     Model comparison, robustness to disguises and training curves.
Shared code (model loading, scoring, settings) is in app/shared.py.

The model only flags comments; a human moderator makes the final decision.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so pages can `import shared`

st.set_page_config(page_title="Spot the Slot: Judol Spam Detection", layout="wide")

page = st.navigation([
    st.Page("views/moderation.py", title="Moderation", icon=":material/shield:", default=True),
    st.Page("views/about.py", title="About the project", icon=":material/info:"),
    st.Page("views/results.py", title="Models & results", icon=":material/science:"),
], position="top")

st.title("Spot the Slot")
st.markdown("##### Judol spam detection in Indonesian YouTube comments")
page.run()
