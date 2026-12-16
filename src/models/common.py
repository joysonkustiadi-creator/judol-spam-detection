"""Shared helpers for all models: loading splits, normalization, augmentation, metrics."""
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

SPLIT_DIR = Path("data/processed/splits")
RESULTS_DIR = Path("results")
EVAL_SETS = ["val", "test", "test_heldout_site", "test_ood"]
INVISIBLE = "​‌‍⁠﻿­"


def load_split(name, train_source="both"):
    df = pd.read_csv(SPLIT_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
    df = df[df["label"].isin(["spam", "legit"])]
    if name == "train" and train_source != "both":
        df = df[df["source"] == train_source]
    return df["text"].tolist(), (df["label"] == "spam").astype(int).to_numpy(), df


def normalize(text):
    """E3: fold styled/fullwidth letters to plain (NFKC), drop invisible characters,
    lowercase, squeeze spaces. Lookalike letters from other alphabets are NOT folded."""
    t = unicodedata.normalize("NFKC", text)
    t = "".join(c for c in t if c not in INVISIBLE)
    return re.sub(r"\s+", " ", t).strip().lower()


# ---------- E2: obfuscation augmentation ----------
_BOLD_UP, _BOLD_LO, _BOLD_DIG = 0x1D400, 0x1D41A, 0x1D7CE
LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7", "g": "9"}
CYRILLIC = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с",
            "x": "х", "y": "у", "A": "А", "E": "Е", "O": "О"}


def _styled(word):
    out = []
    for ch in word:
        if "A" <= ch <= "Z":
            out.append(chr(_BOLD_UP + ord(ch) - 65))
        elif "a" <= ch <= "z":
            out.append(chr(_BOLD_LO + ord(ch) - 97))
        elif "0" <= ch <= "9":
            out.append(chr(_BOLD_DIG + ord(ch) - 48))
        else:
            out.append(ch)
    return "".join(out)


def _fullwidth(word):
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in word)


def _leet(word):
    return "".join(LEET.get(c.lower(), c) if random.random() < 0.6 else c for c in word)


def _spaced(word):
    return random.choice([".", " ", "-", "*"]).join(word)


def _cyrillic(word):
    return "".join(CYRILLIC.get(c, c) for c in word)


def _zero_width(word):
    if len(word) < 3:
        return word
    i = random.randint(1, len(word) - 1)
    return word[:i] + "​" + word[i:]


TECHNIQUES = [_styled, _fullwidth, _leet, _spaced, _cyrillic, _zero_width]


def obfuscate(text, brand=None, technique=None):
    """Disguise the brand token if given (else 1-2 random words) with one technique."""
    f = technique or random.choice(TECHNIQUES)
    words = text.split(" ")
    if brand:
        idx = [i for i, w in enumerate(words) if brand.lower() in w.lower()]
    else:
        idx = []
    if not idx:
        cand = [i for i, w in enumerate(words) if len(w) >= 3]
        idx = random.sample(cand, min(len(cand), random.choice([1, 2]))) if cand else []
    for i in idx:
        words[i] = f(words[i])
    return " ".join(words)


def augment(texts, labels, frame, seed=0):
    """One disguised copy of every spam comment (brand token disguised), plus styled-font
    copies of 15% of legit comments, so 'fancy font' alone never means spam."""
    random.seed(seed)
    out_t, out_y = list(texts), list(labels)
    sites = frame["site"].tolist() if "site" in frame else [""] * len(texts)
    for t, y, s in zip(texts, labels, sites):
        if y == 1:
            out_t.append(obfuscate(t, brand=s or None))
            out_y.append(1)
        elif random.random() < 0.15:
            out_t.append(obfuscate(t, technique=random.choice([_styled, _fullwidth])))
            out_y.append(0)
    return out_t, np.array(out_y)


# ---------- metrics ----------
def best_threshold(y, p):
    """Threshold that maximises spam F1 on the validation set."""
    grid = np.unique(np.round(p, 4))
    best_t, best_f = 0.5, -1
    for t in grid:
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def evaluate(y, p, threshold):
    pred = (p >= threshold).astype(int)
    m = {
        "n": int(len(y)), "spam": int(y.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    if 0 < y.sum() < len(y):
        m["pr_auc"] = float(average_precision_score(y, p))
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        m.update(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                 false_positive_rate=float(fp / max(fp + tn, 1)))
        k = min(50, len(y))
        m["precision_at_50"] = float(y[np.argsort(-p)[:k]].mean())
    else:  # held-out site set is all spam: only recall is meaningful
        m.update(tp=int(pred.sum()), fn=int(len(y) - pred.sum()))
    return m


def save_result(name, result):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def timer():
    start = time.perf_counter()
    return lambda: time.perf_counter() - start
