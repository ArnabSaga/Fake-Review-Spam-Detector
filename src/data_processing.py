from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

from .utils import read_csv

DATA_DIR = Path("data")
RAW_CSV = DATA_DIR / "raw" / "reviews.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_CSV = PROCESSED_DIR / "cleaned_reviews.csv"


_HTML_RE = re.compile(r"<.*?>", re.S)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_WS_RE = re.compile(r"\s+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")  # e.g. "soooo" -> "soo"


def clean_text_for_ml(text: str) -> str:
    """Cleaning for ML (keeps words, removes noise).
    Note: punctuation-based features are computed from RAW text elsewhere.
    """
    if text is None:
        return ""
    text = str(text)
    text = re.sub(_HTML_RE, " ", text)
    text = re.sub(_URL_RE, " ", text)
    text = _REPEAT_CHAR_RE.sub(r"\1\1", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = text.lower()
    text = re.sub(_WS_RE, " ", text).strip()
    return text


def main() -> None:
    df = read_csv(RAW_CSV)

    if "review_text" not in df.columns:
        raise KeyError("reviews.csv must contain 'review_text' column")

    if "label" not in df.columns:
        raise KeyError("reviews.csv must contain 'label' column (0/1). 1=FAKE, 0=GENUINE")

    df["review_text"] = df["review_text"].fillna("").astype(str)
    df["cleaned_text"] = df["review_text"].apply(clean_text_for_ml)

    # Optional fields defaults
    if "rating" not in df.columns:
        df["rating"] = 0
    if "reviewer_id" not in df.columns:
        df["reviewer_id"] = "unknown"
    if "product_id" not in df.columns:
        df["product_id"] = "unknown"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)
    print(f"[OK] Cleaned data written to: {PROCESSED_CSV}")


if __name__ == "__main__":
    main()
