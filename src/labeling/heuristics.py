"""Heuristics used ONLY to choose which comments to label (the candidate pool).

They never decide a label. Annotators never see these scores.

Per-comment signals:
- gambling vocabulary (Indonesian slang and terms, incl. indicators from Santika et al. 2025)
- site-name pattern: letters followed by 2-3 digits, e.g. "abcd88" (also when split by dots/spaces)
- leet brand token: digits mixed INSIDE a word, e.g. "h0k1w1n" (invented example; real ones were seen in the pilot data)
- styled Unicode letters (Mathematical Alphanumeric block, fullwidth, enclosed letters)
- Cyrillic/Greek letters mixed into Latin text (lookalikes)
- invisible characters inside words (zero-width etc.; emoji joiners are ignored)

Corpus-level signals (need all comments at once, see score_frame):
- near-duplicate templates: same normalized text posted 3+ times
- repeated brand: the same site-like token appearing in 3+ different comments,
  even when the surrounding sentence changes ("X lagi rame nih", "X sering muncul")

Version 3 (2026-11-18): scope widened from judol to all promotional spam. Added
self-promotion, commercial, scam and contact signals; judol signals kept as one type.

Version 2 (2026-11-18): ignore Indonesian '2' repetition (hati2), added leet tokens and repeated brands, lowered the weight of
styled Unicode alone (common in normal comments), ignore emoji zero-width joiners.
"""
import hashlib
import re
import unicodedata
from collections import Counter

GAMBLING_TERMS = [
    "slot", "gacor", "maxwin", "max win", "jepe", "jp", "jackpot", "togel", "judol",
    "depo", "deposit", "wd", "withdraw", "scatter", "rtp", "zeus", "olympus",
    "mahjong", "bandar", "situs", "auto sultan", "cuan", "modal receh", "nagih",
    "pola", "bocoran", "link alternatif", "4d", "toto", "hoki",
]
INVITATION_TERMS = ["main di", "coba", "gampang", "join", "daftar", "cek bio", "cek profil", "buruan"]

# Promotional spam beyond gambling (scope v3). Phrases aimed at OTHER readers.
SELF_PROMO_TERMS = [
    "cek channel", "cek chanel", "mampir channel", "mampir ke channel", "mampir chanel",
    "kunjungi channel", "subscribe balik", "sub balik", "subs balik", "sub4sub", "subforsub",
    "follow balik", "folback", "followback", "saling subscribe", "saling sub",
    "cek video aku", "nonton video aku", "link di bio", "cek bio", "cek profil",
]
COMMERCIAL_TERMS = [
    "jual", "dijual", "open order", "harga", "murah", "promo", "diskon", "jasa", "joki",
    "top up murah", "followers murah", "subscriber murah", "admin", "order sekarang",
    "hubungi", "chat wa", "via wa", "whatsapp", "telegram",
]
SCAM_TERMS = [
    "giveaway", "hadiah", "klaim", "saldo dana", "dana kaget", "pinjol", "pinjaman",
    "transfer", "investasi", "profit", "penghasilan", "kerja dari rumah", "cuma modal",
]
URL_RE = re.compile(r"(https?://|www\.|\bt\.me/|\bbit\.ly/|\b[a-z0-9-]{3,}\.(com|id|net|xyz|site|online|vip|top|link)\b)", re.IGNORECASE)
CONTACT_RE = re.compile(r"\[PHONE\]|\bwa\b|\bwhatsapp\b|\btelegram\b|\bt\.me\b|\bdm\b", re.IGNORECASE)


def _terms_re(terms):
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)


SELF_PROMO_RE = _terms_re(SELF_PROMO_TERMS)
COMMERCIAL_RE = _terms_re(COMMERCIAL_TERMS)
SCAM_RE = _terms_re(SCAM_TERMS)

TERM_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in GAMBLING_TERMS) + r")\b", re.IGNORECASE)
INVITE_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in INVITATION_TERMS) + r")\b", re.IGNORECASE)
SITE_NAME_RE = re.compile(r"\b[a-z]{3,}\d{2,3}\b", re.IGNORECASE)
# a word with a digit between two letters, at least 2 letters overall: h0k1w1n, s1tus, j3pe
LEET_RE = re.compile(r"\b(?=[a-z0-9]{4,15}\b)(?=(?:[0-9]*[a-z]){2})[a-z0-9]*[a-z][0-9]+[a-z][a-z0-9]*\b")
INVISIBLE_CHARS = {"​", "‌", "‍", "⁠", "﻿", "­"}
SPLIT_RUN_RE = re.compile(r"(?<!\w)\w(?:[\s.\-_*|]+\w(?!\w)){2,}")


def normalize(text: str) -> str:
    """NFKC fold (styled letters -> plain), drop invisibles, lowercase, squeeze spaces."""
    t = unicodedata.normalize("NFKC", text or "")
    t = "".join(ch for ch in t if ch not in INVISIBLE_CHARS)
    return re.sub(r"\s+", " ", t).strip().lower()


def collapse_separators(text: str) -> str:
    """'x.y.z 8 8 depo' -> 'xyz88 depo': joins runs of 3+ single characters
    separated by spaces or symbols, so split site names can be matched.
    Normal words are left alone."""
    return SPLIT_RUN_RE.sub(lambda m: re.sub(r"[\s.\-_*|]+", "", m.group(0)), text)


def has_styled_unicode(text: str) -> bool:
    for ch in text or "":
        cp = ord(ch)
        if 0x1D400 <= cp <= 0x1D7FF or 0xFF01 <= cp <= 0xFF5E or 0x24B6 <= cp <= 0x24E9:
            return True
    return False


def has_mixed_script(text: str) -> bool:
    latin = other = False
    for ch in text or "":
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if name.startswith("LATIN"):
            latin = True
        elif name.startswith(("CYRILLIC", "GREEK")):
            other = True
    return latin and other


def has_invisible(text: str) -> bool:
    """Invisible character with a letter or digit on both sides (hidden inside a word).
    Zero-width joiners inside emoji sequences are ignored."""
    text = text or ""
    for i, ch in enumerate(text):
        if ch in INVISIBLE_CHARS and 0 < i < len(text) - 1:
            if text[i - 1].isalnum() and text[i + 1].isalnum():
                return True
    return False


IGNORE_PATH = "configs/heuristics_ignore.txt"


def _load_ignore() -> set:
    """Tokens listed in configs/heuristics_ignore.txt (creator names, normal words, insults)."""
    try:
        with open(IGNORE_PATH, encoding="utf-8") as f:
            return {ln.strip().lower() for ln in f if ln.strip() and not ln.startswith("#")}
    except FileNotFoundError:
        return set()


IGNORED_TOKENS = _load_ignore()

# Indonesian informal writing uses "2" for word repetition: hati2, jalan2, akar2nya.
REDUP_RE = re.compile(r"^[a-z]+2[a-z]*$")


def _leet_tokens(text: str) -> list:
    return [m.group(0) for m in LEET_RE.finditer(text)
            if not REDUP_RE.match(m.group(0)) and m.group(0) not in IGNORED_TOKENS]


def brand_tokens(text: str) -> set:
    """Site-like tokens in a comment: letters+digits ('abc88') or leet ('h0k1w1n')."""
    norm = normalize(text)
    found = set()
    for t in (norm, collapse_separators(norm)):
        found.update(m.group(0) for m in SITE_NAME_RE.finditer(t)
                     if m.group(0) not in IGNORED_TOKENS)
        found.update(_leet_tokens(t))
    return found


def signals(text: str) -> dict:
    norm = normalize(text)
    collapsed = collapse_separators(norm)
    return {
        "sig_terms": len(TERM_RE.findall(norm)),
        "sig_invite": len(INVITE_RE.findall(norm)),
        "sig_site_name": any(m.group(0) not in IGNORED_TOKENS
                             for t in (norm, collapsed) for m in SITE_NAME_RE.finditer(t)),
        "sig_leet": bool(_leet_tokens(norm) or _leet_tokens(collapsed)),
        "sig_styled": has_styled_unicode(text),
        "sig_mixed_script": has_mixed_script(text),
        "sig_invisible": has_invisible(text),
        "sig_self_promo": len(SELF_PROMO_RE.findall(norm)),
        "sig_commercial": len(COMMERCIAL_RE.findall(norm)),
        "sig_scam": len(SCAM_RE.findall(norm)),
        "sig_url": bool(URL_RE.search(norm)),
        "sig_contact": bool(CONTACT_RE.search(text or "")),
    }


def candidate_score(sig: dict, dup_count: int, repeated_brand: bool = False) -> float:
    """Higher = more likely worth labeling as a spam candidate. Not a label."""
    brandish = sig["sig_site_name"] or sig["sig_leet"]
    obfuscated = sig["sig_styled"] or sig["sig_mixed_script"] or sig["sig_invisible"]
    return (
        1.0 * min(sig["sig_terms"], 3)
        + 0.5 * min(sig["sig_invite"], 2)
        + 1.0 * sig["sig_site_name"]
        + 1.5 * sig["sig_leet"]
        + 0.5 * obfuscated                     # fancy fonts alone are common and weak
        + 1.5 * (obfuscated and brandish)      # styled/hidden site name is strong
        + 1.0 * (obfuscated and sig["sig_terms"] > 0)  # gambling word in disguised text
        + 1.0 * (dup_count >= 3)
        + 2.5 * repeated_brand
        # non-gambling promotion (scope v3)
        + 2.0 * min(sig.get("sig_self_promo", 0), 1)
        + 1.0 * min(sig.get("sig_commercial", 0), 2)
        + 1.0 * min(sig.get("sig_scam", 0), 2)
        + 1.5 * sig.get("sig_url", False)
        + 1.5 * sig.get("sig_contact", False)
    )


def likely_type(sig: dict, repeated_brand: bool = False) -> str:
    """Rough guess of which spam type a candidate resembles. For diagnostics only."""
    judol = (sig["sig_terms"] + 2 * (sig["sig_site_name"] or sig["sig_leet"]) + 2 * repeated_brand)
    scores = {
        "judol": judol,
        "self_promo": 2 * sig.get("sig_self_promo", 0),
        "commercial": sig.get("sig_commercial", 0) + sig.get("sig_contact", False),
        "scam": sig.get("sig_scam", 0),
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


def template_id(text: str) -> str:
    key = collapse_separators(normalize(text))
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def score_frame(df):
    """Add signal columns, template ids, repeated-brand flags and cand_score to a
    DataFrame with a 'text' column. Returns a new DataFrame."""
    import pandas as pd

    df = df.copy().reset_index(drop=True)
    sig = df["text"].apply(signals).apply(pd.Series)
    df = pd.concat([df, sig], axis=1)
    df["template_id"] = df["text"].apply(template_id)
    df["dup_count"] = df.groupby("template_id")["text"].transform("count")

    tokens = df["text"].apply(brand_tokens)
    token_counts = Counter(tok for toks in tokens for tok in toks)
    df["brand_tokens"] = tokens.apply(lambda s: " ".join(sorted(s)))
    df["sig_repeated_brand"] = tokens.apply(lambda s: any(token_counts[t] >= 3 for t in s))

    df["likely_type"] = [likely_type(s, r) for s, r in
                         zip(sig.to_dict("records"), df["sig_repeated_brand"])]
    df["cand_score"] = [
        candidate_score(s, d, r) for s, d, r in
        zip(sig.to_dict("records"), df["dup_count"], df["sig_repeated_brand"])
    ]
    return df


# Words that appear in BOTH spam and normal comments: used to find hard negatives.
AMBIGUOUS_RE = re.compile(r"\b(gacor|main|coba|slot|judol|judi|jackpot|cuan|add aku|subscribe|follow|channel)\b", re.IGNORECASE)


def is_hard_negative_candidate(text: str, sig: dict) -> bool:
    """Contains a word shared with spam, but none of the strong spam signals."""
    strong = (sig["sig_site_name"] or sig.get("sig_leet") or sig["sig_styled"]
              or sig["sig_mixed_script"] or sig["sig_invisible"] or sig["sig_terms"] >= 2
              or sig.get("sig_repeated_brand") or sig.get("sig_self_promo")
              or sig.get("sig_url") or sig.get("sig_contact"))
    return bool(AMBIGUOUS_RE.search(normalize(text))) and not strong