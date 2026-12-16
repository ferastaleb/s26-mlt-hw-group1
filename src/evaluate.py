
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)


def compute_metrics(model, X, y):
    """Return the 5 homework metrics for one model on one dataset."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]  # probability of churn
    return {
        "accuracy": round(accuracy_score(y, y_pred), 4),
        "precision": round(precision_score(y, y_pred), 4),
        "recall": round(recall_score(y, y_pred), 4),
        "f1": round(f1_score(y, y_pred), 4),
        "roc_auc": round(roc_auc_score(y, y_prob), 4),
    }


def plot_roc_curves(models, X, y, path):
    """One figure with the ROC curve of every model."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X, y, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC curves (test set)")
    ax.legend()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(models, X, y, path):
    """One confusion matrix per model, side by side."""
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4))
    for ax, (name, model) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_estimator(
            model, X, y, display_labels=["No churn", "Churn"],
            ax=ax, colorbar=False,
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
