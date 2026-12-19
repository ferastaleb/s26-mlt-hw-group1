---
title: Customer Churn Predictor
emoji: 📉
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

# Customer Churn Prediction

A web app that predicts whether a telecom customer is likely to leave (churn),
built with classical machine learning (scikit-learn) and Streamlit.

> MCS, Machine Learning Techniques homework. Group number: _TODO_

## Links

- **Live app:** _TODO (Hugging Face Space URL)_
- **PDF report:** _TODO_

## Team

| Name | Student ID | GitHub |
|------|------------|--------|
| _TODO_ | _TODO_ | _TODO_ |

## Project structure

```
data/        the Telco churn CSV (committed, unchanged)
notebooks/   exploration and EDA notebooks
src/         ML pipeline: preprocessing, training, evaluation
models/      saved trained models (.joblib)
app/         Streamlit web app
reports/     charts and tables for the report
```

## Models

Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.
Results table: _TODO_

## Dataset download

The CSV is already included in `data/`, so cloning the repo is enough.
To download it yourself from the original source:

1. Open https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Click **Download** (a free Kaggle account is needed).
3. Unzip and put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the `data/` folder.

## Setup and run

```bash
git clone <this repo URL>
cd <repo folder>
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Train the models: _TODO_

Run the app: _TODO_

## How we work

See [CONTRIBUTING.md](CONTRIBUTING.md).
