"""Evaluate the serialized pipeline on the reproducible held-out test partition."""
import json
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report
)
from src.data_pipeline import load_and_clean_data, make_features_target, stratified_split, PROJECT_ROOT

def main():
    model = joblib.load(PROJECT_ROOT / "artifacts" / "logistic_churn_pipeline.joblib")
    config = json.loads((PROJECT_ROOT / "artifacts" / "classification_threshold.json").read_text())
    threshold = float(config["threshold"])
    data = load_and_clean_data()
    X, y = make_features_target(data)
    _, _, X_test, _, _, y_test = stratified_split(X, y)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities)
    }
    print(json.dumps(metrics, indent=2))
    print("\\nConfusion matrix:\\n", confusion_matrix(y_test, predictions))
    print("\\nClassification report:\\n", classification_report(
        y_test, predictions, target_names=["No Churn", "Churn"], zero_division=0
    ))

if __name__ == "__main__":
    main()
