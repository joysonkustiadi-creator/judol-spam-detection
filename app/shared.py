"""Shared code for the Spot the Slot pages: paths, settings, model loading and scoring."""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # heuristics.py reads configs/ with a relative path
load_dotenv(ROOT / ".env")  # before any setting() call, so HF_MODEL_REPO in .env works locally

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
# Invented examples for the "Check one comment" tab (ABCD88 is a made-up site name).
EXAMPLES = {
    "Spam example": "Lagi butuh cuan? Main di ABCD88 aja, gacor parah, maxwin tiap hari! "
                    "Daftar sekarang, link di bio 🔥",
    "Disguised spam": "𝐒𝐋𝐎𝐓 𝐆𝐀𝐂𝐎𝐑 hari ini cuma di 𝐀𝐁𝐂𝐃𝟖𝟖, langsung WD 🤑",
    "Normal comment": "Rotasi jungle-nya rapi banget bang, bikin tutorial build Lancelot dong 👍",
}
FLAGGED_COLOR, OK_COLOR = "#d64545", "#2e9e6a"
LOGS = ROOT / "logs"
FIGURES = RESULTS / "figures"


def ink():
    """Text/rule colour for chart marks that must stay readable in light and dark theme."""
    return "#fafafa" if st.context.theme.type == "dark" else "#31333f"


def surface():
    """Page background, used for the thin gap drawn around chart marks."""
    return "#0e1117" if st.context.theme.type == "dark" else "#ffffff"


def family_colors():
    """Fixed colours per model family (categorical slots 1-3, stepped for the theme)."""
    dark = st.context.theme.type == "dark"
    return {"TF-IDF + LR": "#338ced" if dark else "#257de0",
            "char-CNN": "#e76624" if dark else "#f47230",
            "IndoBERT": "#00a888" if dark else "#00b894"}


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


@st.cache_data(show_spinner="Scoring comments...", max_entries=32)
def spam_scores(model_name, texts):
    """Probabilities for a tuple of texts. Cached per model, so moving the threshold slider or
    toggling a filter does not run the model again: the threshold only changes the labels."""
    score, _ = load_model(model_name)
    return np.asarray(score(list(texts)), dtype=float)


@st.cache_data(show_spinner=False, max_entries=32)
def flag_lists(texts):
    return [red_flags(t) for t in texts]


def score_frame(df, model_name, thr):
    df = df.copy()
    df["text"] = df["text"].astype(str)
    texts = tuple(df["text"])
    df["spam_probability"] = np.round(spam_scores(model_name, texts), 3)
    df["flag"] = np.where(df["spam_probability"] >= thr, "REVIEW: likely judol spam", "ok")
    df["red_flags"] = ["; ".join(f) for f in flag_lists(texts)]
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
