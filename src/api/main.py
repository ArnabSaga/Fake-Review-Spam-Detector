from __future__ import annotations

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
from scipy.sparse import hstack, csr_matrix

from ..utils import load_pickle
from ..data_processing import clean_text_for_ml
from ..feature_engineering import meta_features
from ..explain import build_reasons

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"

app = FastAPI(
    title="Fake Review & Spam Detector API",
    version="1.0.0",
    description="Detects fake/spam e-commerce reviews using TF-IDF + Logistic Regression.",
)

model = load_pickle(MODEL_PATH)
vectorizer = load_pickle(VECTORIZER_PATH)
scaler = load_pickle(SCALER_PATH)


class PredictRequest(BaseModel):
    review_text: str = Field(..., minLength=1)
    rating: int = Field(0, ge=0, le=5)
    reviewer_id: str = Field("unknown")
    product_id: str = Field("unknown")


class PredictResponse(BaseModel):
    label: str
    probability: float
    risk_score: int
    reasons: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    df = pd.DataFrame(
        [{
            "review_text": req.review_text,
            "rating": req.rating,
            "reviewer_id": req.reviewer_id,
            "product_id": req.product_id,
        }]
    )

    cleaned = clean_text_for_ml(req.review_text)
    X_text = vectorizer.transform([cleaned])

    meta = meta_features(df)
    X_meta = scaler.transform(meta.values)
    X_meta = csr_matrix(X_meta)

    X = hstack([X_text, X_meta]).tocsr()

    proba = float(model.predict_proba(X)[0, 1])
    label = "FAKE" if proba >= 0.5 else "GENUINE"
    risk_score = int(round(proba * 100))

    reasons = build_reasons(req.review_text, req.rating)
    if not reasons:
        reasons = ["No obvious spam patterns detected."]

    return PredictResponse(
        label=label,
        probability=proba,
        risk_score=risk_score,
        reasons=reasons,
    )
