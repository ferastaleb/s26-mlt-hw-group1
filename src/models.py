"""The models we compare and the hyperparameters GridSearchCV tries.

Each entry is: name -> (classifier, parameter grid).
Grid keys start with "clf__" because the classifier is the "clf" step
of the pipeline built in train.py.
class_weight="balanced" handles the class imbalance (~26% churn).
"""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

SEED = 42

MODELS = {
    "Logistic Regression": (
        LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=1000),
        {
            "clf__C": [0.01, 0.1, 1, 10],
            "clf__penalty": ["l1", "l2"],
        },
    ),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        {
            "clf__max_depth": [3, 5, 7, 10],
            "clf__min_samples_split": [2, 20, 50],
            "clf__criterion": ["gini", "entropy"],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
        {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [5, 10, None],
            "clf__max_features": ["sqrt", 0.5],
        },
    ),
    # GradientBoosting has no class_weight option, so train.py gives it
    # balanced sample weights instead (same effect).
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=SEED),
        {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3, 4],
        },
    ),
}
