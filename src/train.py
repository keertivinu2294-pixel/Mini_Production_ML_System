"""Train candidate churn models, tune the threshold on validation, and export artifacts."""
import json
from pathlib import Path
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve
)
from sklearn.base import clone
import joblib

from src.data_pipeline import load_and_clean_data, make_features_target, stratified_split, PROJECT_ROOT

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "logistic_churn_pipeline.joblib"
THRESHOLD_PATH = ARTIFACT_DIR / "classification_threshold.json"
METRICS_PATH = ARTIFACT_DIR / "test_metrics.json"

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical)
    ], remainder="drop")

def metric_dict(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities))
    }

def main():
    data = load_and_clean_data()
    X, y = make_features_target(data)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y)
    preprocessor = build_preprocessor(X_train)

    candidates = {
        "DummyClassifier": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", DummyClassifier(strategy="prior"))
        ]),
        "LogisticRegression": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ))
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=42,
                n_jobs=-1, min_samples_leaf=2
            ))
        ])
    }

    validation_results = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        validation_results[name] = metric_dict(y_val, probs, 0.5)

    selected_model = candidates["LogisticRegression"]
    val_probabilities = selected_model.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, val_probabilities)
    f1_values = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-10
    )
    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_metrics = metric_dict(y_test, test_probabilities, best_threshold)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, MODEL_PATH)
    THRESHOLD_PATH.write_text(json.dumps({
        "model": "Logistic Regression",
        "threshold": best_threshold,
        "positive_class": "Churn",
        "selection_method": "Maximum F1 on validation set"
    }, indent=4))
    METRICS_PATH.write_text(json.dumps({
        "validation_metrics_at_default_threshold": validation_results,
        "selected_threshold": best_threshold,
        "test_metrics": test_metrics,
        "split_sizes": {
            "train": len(X_train), "validation": len(X_val), "test": len(X_test)
        }
    }, indent=4))
    print("Training and export completed.")
    print("Selected validation threshold:", round(best_threshold, 4))
    print("Independent test metrics:", json.dumps(test_metrics, indent=2))
    print("Saved:", MODEL_PATH)
    print("Saved:", THRESHOLD_PATH)
    print("Saved:", METRICS_PATH)

if __name__ == "__main__":
    main()
