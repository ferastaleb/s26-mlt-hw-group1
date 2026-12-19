"""Customer Churn Prediction app.

Run from the repository root with:
    streamlit run app/app.py
"""
from pathlib import Path

import joblib
import streamlit as st

from about_page import show_about_page
from predict_page import show_predict_page

ROOT = Path(__file__).parent.parent          # the repository root
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
FIGURES_DIR = ROOT / "reports" / "figures"

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="centered")


@st.cache_resource  # load the model once, not on every click
def load_model():
    return joblib.load(MODEL_PATH)


st.title("📉 Customer Churn Predictor")
predict_tab, about_tab = st.tabs(["Predict", "About"])

with predict_tab:
    if MODEL_PATH.exists():
        show_predict_page(load_model())
    else:
        st.error("The model file models/best_model.joblib is missing. "
                 "Run the training script first.")

with about_tab:
    show_about_page(METRICS_PATH, FIGURES_DIR)
