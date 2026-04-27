<!-- 1 -->
pip install -r requirements.txt

<!-- 2 -->

python -m src.data_processing
python -m src.feature_engineering
python -m src.model


<!-- 3 => Run the Backend API (FastAPI) -->

uvicorn src.api.main:app --reload

<!-- 4 => Run the Frontend (Streamlit) -->

streamlit run src/streamlit_app.py
