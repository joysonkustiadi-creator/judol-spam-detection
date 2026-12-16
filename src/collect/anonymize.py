"""Anonymization applied before any comment text is saved.

Removes the parts of a comment that identify viewers:
- @mentions of other users -> "@USER"
- YouTube channel/profile URLs -> "[CHANNEL_URL]"
- Indonesian phone numbers -> "[PHONE]" (common in commercial spam, but personal data)

Other URLs are kept as text because they can be a spam signal,
but nobody should ever open them (see the labeling guideline).
"""
import re

MENTION_RE = re.compile(r"@[\w.\-]{2,}", re.UNICODE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?62|0)8\d(?:[\s.\-]?\d){6,10}(?!\d)")
CHANNEL_URL_RE = re.compile(
    r"https?://(?:www\.|m\.)?youtube\.com/(?:@|channel/|c/|user/)[^\s]+",
    re.IGNORECASE,
)


def anonymize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = CHANNEL_URL_RE.sub("[CHANNEL_URL]", text)
    text = MENTION_RE.sub("@USER", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text
