import streamlit as st
import requests

st.set_page_config(page_title="Fake Review Detector", layout="centered")

st.title("🛒 Fake Review & Spam Detector (E-commerce Focus)")
st.caption("TF-IDF + Logistic Regression + Explainable Rules")

api_url = st.text_input("API URL", value="http://127.0.0.1:8000")

review_text = st.text_area(
    "Paste a review",
    height=160,
    placeholder="Write or paste an e-commerce review here...",
)
rating = st.selectbox("Rating (optional)", [0, 1, 2, 3, 4, 5], index=0)
reviewer_id = st.text_input("Reviewer ID (optional)", value="u_demo")
product_id = st.text_input("Product ID (optional)", value="p_demo")

if st.button("🔍 Analyze Review"):
    if not review_text.strip():
        st.error("Review text is required.")
    else:
        payload = {
            "review_text": review_text,
            "rating": rating,
            "reviewer_id": reviewer_id,
            "product_id": product_id,
        }

        try:
            res = requests.post(f"{api_url}/predict", json=payload, timeout=10)
            res.raise_for_status()
            data = res.json()

            st.subheader("Result")
            st.write(f"**Label:** {data['label']}")
            st.write(f"**Probability:** {data['probability']:.3f}")
            st.write(f"**Risk Score:** {data['risk_score']} / 100")

            st.subheader("Reasons")
            for r in data["reasons"]:
                st.write(f"- {r}")

        except Exception as e:
            st.error(f"API error: {e}")
            st.info("Make sure API is running: uvicorn src.api.main:app --reload")
