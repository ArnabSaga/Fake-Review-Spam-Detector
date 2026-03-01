import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .utils import read_csv, write_pickle

PROCESSED_CSV = Path("data") / "processed" / "cleaned_reviews.csv"
ARTIFACTS_DIR = Path("artifacts")

VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
FEATURE_META_ORDER_PATH = ARTIFACTS_DIR / "meta_feature_order.txt"

X_PATH = ARTIFACTS_DIR / "X.npz"
Y_PATH = ARTIFACTS_DIR / "y.npy"

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_MULTI_PUNCT_RE = re.compile(r"[!?]{3,}")
_REPEAT_WORD_RE = re.compile(r"\b(\w+)\b(?:\s+\1\b){2,}", re.I)


def meta_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    IMPORTANT: This function is imported by the FastAPI server.
    Do NOT rename it.
    """
    raw = df["review_text"].fillna("").astype(str)

    word_count = raw.apply(lambda s: len(s.split()))
    char_count = raw.str.len()
    exclam = raw.str.count("!")
    question = raw.str.count(r"\?")
    url_count = raw.apply(lambda s: len(_URL_RE.findall(s)))
    caps_ratio = raw.apply(lambda s: (sum(1 for c in s if c.isupper()) / max(len(s), 1)))

    extreme_rating = pd.Series(0, index=df.index)
    if "rating" in df.columns:
        r = pd.to_numeric(df["rating"], errors="coerce").fillna(0).astype(int)
        extreme_rating = r.apply(lambda x: 1 if x in (1, 5) else 0)

    repetition_flag = raw.apply(lambda s: 1 if _REPEAT_WORD_RE.search(s or "") else 0)
    hype_punct_flag = raw.apply(lambda s: 1 if _MULTI_PUNCT_RE.search(s or "") else 0)

    reviewer_count = pd.Series(1, index=df.index)
    if "reviewer_id" in df.columns:
        reviewer_count = df["reviewer_id"].fillna("unknown").astype(str).map(
            df["reviewer_id"].fillna("unknown").astype(str).value_counts()
        ).fillna(1)

    meta = pd.DataFrame(
        {
            "word_count": word_count,
            "char_count": char_count,
            "exclam": exclam,
            "question": question,
            "url_count": url_count,
            "caps_ratio": caps_ratio,
            "extreme_rating": extreme_rating,
            "repetition_flag": repetition_flag,
            "hype_punct_flag": hype_punct_flag,
            "reviewer_review_count": reviewer_count,
        }
    )
    return meta


def main() -> None:
    df = read_csv(PROCESSED_CSV)

    if "cleaned_text" not in df.columns:
        raise KeyError("Processed CSV missing 'cleaned_text'. Run data_processing first.")
    if "label" not in df.columns:
        raise KeyError("Processed CSV missing 'label'.")

    dataset_size = len(df)
    min_df_value = 1 if dataset_size < 50 else 2

    print(f"[INFO] Dataset size: {dataset_size}")
    print(f"[INFO] Using min_df={min_df_value}")

    vectorizer = TfidfVectorizer(
        max_features=6000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min_df_value,
    )

    X_text = vectorizer.fit_transform(df["cleaned_text"].fillna("").astype(str))
    if X_text.shape[1] == 0:
        raise ValueError("No TF-IDF terms left. Use more data or lower min_df.")

    meta = meta_features(df)
    scaler = StandardScaler()
    X_meta = scaler.fit_transform(meta.values)
    X_meta = csr_matrix(X_meta)

    X = hstack([X_text, X_meta]).tocsr()
    y = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int).values

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    write_pickle(vectorizer, VECTORIZER_PATH)
    write_pickle(scaler, SCALER_PATH)
    FEATURE_META_ORDER_PATH.write_text("\n".join(meta.columns.tolist()), encoding="utf-8")

    save_npz(X_PATH, X)
    np.save(Y_PATH, y)

    print("[OK] Feature engineering complete.")
    print(f"[OK] TF-IDF features: {X_text.shape[1]}")
    print(f"[OK] Total features: {X.shape[1]}")
    print(f"[OK] Saved artifacts in: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()