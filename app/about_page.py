"""The About tab: what the models are and how well each one did."""
import json

import pandas as pd
import streamlit as st

ALGORITHMS = {
    "Logistic Regression": "A linear model that turns a weighted sum of the features "
                           "into a probability with the sigmoid function.",
    "Decision Tree": "Splits customers into groups with yes/no questions on the features, "
                     "like a flowchart.",
    "Random Forest": "Many decision trees, each trained on a random sample of the data; "
                     "they vote on the answer (bagging).",
    "Gradient Boosting": "Builds small trees one after another; each new tree fixes the "
                         "mistakes of the ones before it (boosting).",
}


def show_about_page(metrics_path, figures_dir):
    st.header("About the model")
    st.write(
        "This app predicts whether a telecom customer will leave (churn). "
        "It was trained on the IBM Telco Customer Churn dataset (7,043 customers) "
        "using classical machine learning only."
    )

    st.subheader("Algorithms we compared")
    for name, description in ALGORITHMS.items():
        st.markdown(f"- **{name}**: {description}")

    if not metrics_path.exists():
        st.warning("metrics.json was not found, so the comparison cannot be shown.")
        return

    with open(metrics_path) as f:
        metrics = json.load(f)
    best = metrics["best_model"]

    # One row per model, one column per metric.
    table = pd.DataFrame(metrics["models"]).T
    scores = table[["accuracy", "precision", "recall", "f1", "roc_auc"]].astype(float)

    # Why this model was chosen: F1 on the validation set.
    selection = pd.DataFrame({
        "Validation F1": table["validation"].apply(lambda v: v["f1"]),
        "Test F1": table["f1"],
    }).astype(float)

    st.subheader("How we chose the best model")
    st.success(f"Best model: **{best}** (used for the predictions in this app)")
    st.write(
        f"We chose {best} because it has the highest F1-score on the validation "
        f"set ({selection.loc[best, 'Validation F1']:.3f}). The test set was not used "
        "to choose, so it stays a fair final check. The scores are close, so another "
        "model can score slightly higher on the test set."
    )
    st.dataframe(selection.style.format("{:.3f}").highlight_max(color="#c8e6c9"),
                 width="stretch")

    st.subheader("Performance on the test set")
    st.dataframe(scores.style.format("{:.3f}").highlight_max(color="#c8e6c9"),
                 width="stretch")
    st.bar_chart(scores, stack=False)

    with st.expander("Best hyperparameters found by GridSearchCV"):
        for name, row in table.iterrows():
            st.markdown(f"**{name}**: `{row['best_params']}`")

    for picture, caption in [("roc_curves.png", "ROC curves"),
                             ("confusion_matrices.png", "Confusion matrices")]:
        path = figures_dir / picture
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")
