"""Train, tune and compare all models, then save the best one.

Run from the repo root:  python src/train.py
"""
import json
import os

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from data import load_clean_data
from evaluate import compute_metrics, plot_confusion_matrices, plot_roc_curves
from models import MODELS, SEED
from preprocessing import build_preprocessor

os.makedirs("models", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

# 1. Load the cleaned data and separate features (X) from target (y).
df = load_clean_data()
X = df.drop(columns=["Churn"])
y = df["Churn"]

# 2. Split 70% train / 15% validation / 15% test, stratified by Churn.
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)
print(f"Train {len(X_train)} | Validation {len(X_val)} | Test {len(X_test)}")

# 3. Tune every model with GridSearchCV (5-fold CV on the training set).
best_models = {}
results = {}
for name, (classifier, param_grid) in MODELS.items():
    print(f"\nTuning {name} ...")
    pipeline = Pipeline([("prep", build_preprocessor()), ("clf", classifier)])
    search = GridSearchCV(pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)

    if name == "Gradient Boosting":
        # No class_weight option here, so pass balanced weights per row.
        weights = compute_sample_weight("balanced", y_train)
        search.fit(X_train, y_train, clf__sample_weight=weights)
    else:
        search.fit(X_train, y_train)

    model = search.best_estimator_
    best_models[name] = model
    results[name] = {
        "best_params": search.best_params_,
        "cv_f1": round(search.best_score_, 4),
        "validation": compute_metrics(model, X_val, y_val),
        "test": compute_metrics(model, X_test, y_test),
    }
    print("  best params:", search.best_params_)
    print("  validation:", results[name]["validation"])

# 4. Pick the best model by F1 on the validation set
#    (F1 balances precision and recall, which suits imbalanced data).
best_name = max(results, key=lambda n: results[n]["validation"]["f1"])
print(f"\nBest model (validation F1): {best_name}")

# 5. Final comparison on the held-out test set.
table = pd.DataFrame({n: r["test"] for n, r in results.items()}).T
print("\nTest set metrics:")
print(table.to_string())
table.to_csv("reports/metrics_table.csv")

plot_roc_curves(best_models, X_test, y_test, "reports/figures/roc_curves.png")
plot_confusion_matrices(best_models, X_test, y_test,
                        "reports/figures/confusion_matrices.png")

# 6. Save the best model (preprocessing + classifier) and the metrics for the app.
joblib.dump(best_models[best_name], "models/best_model.joblib")

metrics = {"best_model": best_name, "models": {}}
for name, r in results.items():
    metrics["models"][name] = {**r["test"], "best_params": r["best_params"],
                               "cv_f1": r["cv_f1"], "validation": r["validation"]}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nSaved models/best_model.joblib and models/metrics.json")
