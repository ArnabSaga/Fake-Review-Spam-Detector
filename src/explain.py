from __future__ import annotations

import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_REPEAT_WORD_RE = re.compile(r"\b(\w+)\b(?:\s+\1\b){2,}", re.I)
_MULTI_PUNCT_RE = re.compile(r"[!?]{3,}")


def build_reasons(review_text: str, rating: int | None = None) -> list[str]:
    text = (review_text or "").strip()
    reasons: list[str] = []

    if len(text.split()) < 8:
        reasons.append("Very short review (low information).")

    exclam = text.count("!")
    if exclam >= 4:
        reasons.append("Excessive exclamation marks (hype pattern).")

    if _URL_RE.search(text):
        reasons.append("Contains suspicious link(s).")

    if _REPEAT_WORD_RE.search(text):
        reasons.append("Repeated words/phrases (copy-paste style).")

    if _MULTI_PUNCT_RE.search(text):
        reasons.append("Spam-like punctuation pattern (!!! / ???).")

    caps = sum(1 for c in text if c.isupper())
    caps_ratio = caps / max(len(text), 1)
    if caps_ratio > 0.25:
        reasons.append("High ALL-CAPS ratio (aggressive promotional style).")

    if rating in (1, 5) and len(text.split()) < 15:
        reasons.append("Extreme rating with short text (suspicious).")

    return reasons
