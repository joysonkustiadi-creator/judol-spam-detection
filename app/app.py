"""Spot the Slot: judol spam moderation assistant (Streamlit).

Run from the project folder:
    streamlit run app/app.py

Three ways to use it:
  1. Check one comment  - paste text, see the spam probability and the visible red flags.
  2. Moderation queue   - upload a CSV with a `text` column; comments are ranked by spam
                          probability so a moderator reviews the riskiest ones first.
  3. Scan a video       - enter a YouTube video ID (needs YOUTUBE_API_KEY in .env); the
                          comments are fetched, scored and ranked. Nothing is saved to disk.

The model only flags comments; a human moderator makes the final decision.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # heuristics.py reads configs/ with a relative path

from src.collect.anonymize import anonymize_text          # noqa: E402
from src.labeling.heuristics import signals               # noqa: E402
from src.models.common import normalize                   # noqa: E402

MODELS = ROOT / "results" / "models"
RESULTS = ROOT / "results"
LABELS = {
    "indobert_norm": "IndoBERT, normalized text (recommended)",
    "indobert": "IndoBERT, raw text",
    "char_cnn": "char-CNN (deep learning baseline)",
    "tfidf_lr": "TF-IDF + Logistic Regression (classical reference)",
}
FLAG_TEXT = {
    "sig_terms": "gambling words (slot, gacor, maxwin, ...)",
    "sig_site_name": "looks like a site name (letters + numbers, e.g. abcd88)",
    "sig_leet": "digits used as letters (e.g. T0GEL)",
    "sig_styled": "styled / fancy Unicode letters",
    "sig_mixed_script": "letters from another alphabet mixed in (e.g. Cyrillic)",
    "sig_invisible": "invisible characters inside words",
    "sig_invite": "invitation words (daftar, join, main di, ...)",
    "sig_url": "link or domain",
    "sig_contact": "contact request (WA, Telegram, DM, phone)",
}


# ---------------- settings & model download ----------------
def setting(name):
    """Read a setting from the environment / .env (local) or Streamlit secrets (cloud)."""
    if os.getenv(name):
        return os.getenv(name)
    try:
        return st.secrets.get(name)
    except Exception:          # no secrets file when running locally
        return None


@st.cache_resource(show_spinner="Downloading the trained models (first start only)...")
def ensure_models():
    """On a cloud deployment the weights are not in the GitHub repo (too large, git-ignored).
    If HF_MODEL_REPO is set and the models are missing, download them from the Hugging Face Hub
    into results/models/. Locally, with the models already present, this does nothing."""
    repo = setting("HF_MODEL_REPO")
    if not repo or (MODELS / "indobert_norm" / "threshold.txt").exists():
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, local_dir=MODELS, token=setting("HF_TOKEN"),
                      allow_patterns=["indobert_norm/*", "char_cnn.pt", "tfidf_lr.pkl"])


# ---------------- model loading ----------------
@st.cache_resource
def load_model(name):
    if name == "tfidf_lr":
        with open(MODELS / "tfidf_lr.pkl", "rb") as fh:
            obj = pickle.load(fh)
        prep = normalize if obj["normalize"] else (lambda t: t)
        vec, clf = obj["vectorizer"], obj["model"]
        return (lambda texts: clf.predict_proba(vec.transform([prep(t) for t in texts]))[:, 1]), obj["threshold"]
    if name == "char_cnn":
        import torch
        from src.models.char_cnn import MAX_LEN, CharCNN, predict
        ck = torch.load(MODELS / "char_cnn.pt", weights_only=False, map_location="cpu")
        stoi = {c: i for i, c in enumerate(ck["itos"])}
        model = CharCNN(len(ck["itos"]))
        model.load_state_dict(ck["state_dict"])
        prep = normalize if ck["normalize"] else (lambda t: t)

        def score(texts):
            X = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
            for i, t in enumerate(texts):
                ids = [stoi.get(c, 1) for c in prep(t)[:MAX_LEN]]
                X[i, :len(ids)] = ids
            return predict(model, torch.from_numpy(X))
        return score, ck["threshold"]
    if name.startswith("indobert"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = MODELS / name
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        thr, norm = (path / "threshold.txt").read_text().split()
        prep = normalize if norm == "1" else (lambda t: t)

        def score(texts):
            out = []
            with torch.no_grad():
                for i in range(0, len(texts), 32):
                    enc = tok([prep(t) for t in texts[i:i + 32]], truncation=True, max_length=128,
                              padding=True, return_tensors="pt")
                    out.append(torch.softmax(model(**enc).logits, -1)[:, 1])
            return torch.cat(out).numpy()
        return score, float(thr)
    raise ValueError(name)


def available_models():
    found = [m for m in ("indobert_norm", "indobert") if (MODELS / m / "threshold.txt").exists()]
    if (MODELS / "char_cnn.pt").exists():
        found.append("char_cnn")
    if (MODELS / "tfidf_lr.pkl").exists():
        found.append("tfidf_lr")
    return found


def test_metrics(name):
    f = RESULTS / f"{name}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if "summary" in d:
        s = d["summary"]
        return {k: s["test"][k]["mean"] for k in ("precision", "recall", "f1")} | {
            "held-out-site recall": s["test_heldout_site"]["recall"]["mean"],
            "OOD false-alarm rate": s["test_ood"]["false_positive_rate"]["mean"]}
    m = d["metrics"]
    return {k: m["test"][k] for k in ("precision", "recall", "f1")} | {
        "held-out-site recall": m["test_heldout_site"]["recall"],
        "OOD false-alarm rate": m["test_ood"]["false_positive_rate"]}


def red_flags(text):
    sig = signals(text)
    return [FLAG_TEXT[k] for k, v in sig.items() if k in FLAG_TEXT and v]


def score_frame(df, score, thr):
    df = df.copy()
    df["text"] = df["text"].astype(str)
    df["spam_probability"] = np.round(score(df["text"].tolist()), 3)
    df["flag"] = np.where(df["spam_probability"] >= thr, "REVIEW: likely judol spam", "ok")
    df["red_flags"] = df["text"].map(lambda t: "; ".join(red_flags(t)))
    return df.sort_values("spam_probability", ascending=False).reset_index(drop=True)


def fetch_video_comments(video_id, api_key, limit):
    import requests
    rows, token = [], None
    while len(rows) < limit:
        params = {"part": "snippet", "videoId": video_id, "maxResults": 100, "order": "relevance",
                  "textFormat": "plainText", "key": api_key}
        if token:
            params["pageToken"] = token
        r = requests.get("https://www.googleapis.com/youtube/v3/commentThreads", params=params, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(r.json().get("error", {}).get("message", r.text[:200]))
        data = r.json()
        for it in data.get("items", []):
            s = it["snippet"]["topLevelComment"]["snippet"]
            rows.append({"comment_id": it["id"], "text": anonymize_text(s.get("textDisplay", ""))})
        token = data.get("nextPageToken")
        if not token:
            break
    return pd.DataFrame(rows[:limit])


# ---------------- UI ----------------
st.set_page_config(page_title="Spot the Slot: Judol Spam Detection", layout="wide")
st.title("Spot the Slot: Judol Spam Detection in Indonesian YouTube Comments")
st.caption("Flags Indonesian YouTube comments that promote online gambling (judi online). "
           "It ranks comments for a human moderator; it does not delete anything by itself.")

ensure_models()
models = available_models()
if not models:
    st.error("No trained model found in results/models/. Run `python -m src.models.run_all` first.")
    st.stop()

with st.sidebar:
    name = st.selectbox("Model", models, format_func=lambda m: LABELS[m])
    score, default_thr = load_model(name)
    thr = st.slider("Decision threshold", 0.05, 0.95, float(round(default_thr, 2)), 0.01,
                    help="Default = threshold chosen on the validation set. Lower it to catch more spam "
                         "(more false alarms); raise it to flag only very confident cases.")
    met = test_metrics(name)
    if met:
        st.markdown("**This model on our test sets**")
        st.dataframe(pd.DataFrame({"value": met}).round(3))
        st.caption("Held-out-site = spam for gambling sites never seen in training. "
                   "OOD = videos outside Mobile Legends.")
    st.info("Known weak spots: a site name with no gambling words around it (for example a "
            "styled brand inside a normal-looking comment), and fan calls to action such as "
            "'streaming yuk, kencengin 1M'. Always review flagged comments manually.")

tab1, tab2, tab3 = st.tabs(["Check one comment", "Moderation queue (CSV)", "Scan a YouTube video"])

with tab1:
    text = st.text_area("Comment", height=110, placeholder="Paste a YouTube comment here")
    if st.button("Check", type="primary") and text.strip():
        p = float(score([text])[0])
        c1, c2 = st.columns([1, 2])
        c1.metric("Spam probability", f"{p:.1%}")
        if p >= thr:
            c1.error("Likely judol spam: send to review")
        else:
            c1.success("Looks legitimate")
        flags = red_flags(text)
        c2.markdown("**Visible red flags** (rule-based, shown to help the moderator; "
                    "the model's score does not come from this list)")
        c2.write("\n".join(f"- {f}" for f in flags) if flags else "None found.")
        if normalize(text) != text.strip().lower():
            c2.markdown("**Text with fancy characters folded (NFKC):**")
            c2.code(normalize(text))

with tab2:
    up = st.file_uploader("CSV file with a `text` column", type="csv")
    if up is not None:
        df = pd.read_csv(up, dtype=str, keep_default_na=False)
        if "text" not in df.columns:
            st.error("The file needs a column named `text`.")
        else:
            out = score_frame(df, score, thr)
            n = int((out.spam_probability >= thr).sum())
            st.write(f"**{n} of {len(out)}** comments flagged for review (threshold {thr:.2f}).")
            st.dataframe(out, height=420)
            st.download_button("Download ranked CSV", out.to_csv(index=False).encode("utf-8"),
                               "moderation_queue.csv", "text/csv")

with tab3:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key = setting("YOUTUBE_API_KEY")
    vid = st.text_input("YouTube video ID (the part after watch?v=)")
    limit = st.number_input("Max comments", 50, 1000, 300, 50)
    if not key:
        st.warning("Add YOUTUBE_API_KEY to .env (local) or to the app's secrets (cloud) to use this tab.")
    elif st.button("Fetch and score", type="primary") and vid.strip():
        try:
            with st.spinner("Fetching comments..."):
                df = fetch_video_comments(vid.strip(), key, int(limit))
        except RuntimeError as e:
            st.error(f"YouTube API error: {e}")
        else:
            if df.empty:
                st.info("No comments returned (comments may be disabled).")
            else:
                out = score_frame(df, score, thr)
                n = int((out.spam_probability >= thr).sum())
                st.write(f"**{n} of {len(out)}** top-level comments flagged ({n / len(out):.1%}).")
                st.dataframe(out.drop(columns=["comment_id"]), height=420)
                st.caption("Fetched comments are kept in memory only and are gone when you close the page.")
