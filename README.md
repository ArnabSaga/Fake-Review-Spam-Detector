# Fake Review & Spam Detector (E-commerce Focus)

This project detects **FAKE/SPAM** vs **GENUINE** product reviews using:
- **TF-IDF (text features)**
- **Behavior/meta features** (rating extremity, caps ratio, links, repetition, etc.)
- **Logistic Regression** classifier

It provides:
- Prediction label (FAKE/GENUINE)
- Probability score
- Risk score (0-100)
- Explainable reasons (rule-based flags)

---

## Folder Structure
- `data/raw/reviews.csv` : input dataset
- `data/processed/cleaned_reviews.csv` : processed data
- `artifacts/` : saved model artifacts
- `src/api/main.py` : FastAPI server
- `src/streamlit_app.py` : demo UI

---

## Dataset Requirements

Your `data/raw/reviews.csv` should contain:

Required:
- `review_text` (string)
- `label` (0 or 1)  -> 1 = FAKE, 0 = GENUINE

Optional (recommended):
- `rating` (1-5)
- `reviewer_id`
- `product_id`

---

## Install
```bash
pip install -r requirements.txt
```

## Run Training
```bash
bash run_training.sh
```

## Run API
```bash
uvicorn src.api.main:app --reload
```

## Run Streamlit Demo
```bash
streamlit run src/streamlit_app.py
```
