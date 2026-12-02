"""Tests for the batch prediction input/output contract."""
import pandas as pd
import pytest
from pathlib import Path
import sys
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serving import predict_batch as batch_module

SAMPLE = ROOT / "data" / "inference" / "unseen_customers.csv"

class StubModel:
    """Small deterministic stand-in to test the CLI contract independently."""
    def __init__(self, columns):
        self.feature_names_in_ = columns

    def predict_proba(self, frame):
        import numpy as np
        p = np.full(len(frame), 0.4)
        return np.column_stack([1 - p, p])

def test_batch_prediction_writes_expected_output(tmp_path, monkeypatch):
    data = pd.read_csv(SAMPLE)
    monkeypatch.setattr(
        batch_module, "load_artifacts",
        lambda: (StubModel(data.drop(columns=["customerID"]).columns.tolist()), 0.35)
    )
    output_file = tmp_path / "predictions.csv"
    result = batch_module.predict_batch(SAMPLE, output_file)
    assert len(result) == 100
    assert list(result.columns) == [
        "customerID", "churn_probability", "churn_prediction", "predicted_status"
    ]
    assert output_file.exists()
    assert result["churn_probability"].between(0, 1).all()
    assert set(result["predicted_status"]) == {"Yes"}

def test_missing_required_feature_is_rejected(tmp_path, monkeypatch):
    data = pd.read_csv(SAMPLE).drop(columns=["MonthlyCharges"])
    input_file = tmp_path / "missing_feature.csv"
    data.to_csv(input_file, index=False)
    expected = pd.read_csv(SAMPLE).drop(columns=["customerID"]).columns.tolist()
    monkeypatch.setattr(
        batch_module, "load_artifacts",
        lambda: (StubModel(expected), 0.35)
    )
    with pytest.raises(ValueError, match="Missing features"):
        batch_module.predict_batch(input_file, tmp_path / "should_not_exist.csv")

def test_unseen_categories_are_passed_through_for_pipeline_handling(tmp_path, monkeypatch):
    data = pd.read_csv(SAMPLE)
    data.loc[0, "InternetService"] = "Satellite"
    data.loc[1, "Contract"] = "Biannual"
    input_file = tmp_path / "unseen_categories.csv"
    data.to_csv(input_file, index=False)
    expected = data.drop(columns=["customerID"]).columns.tolist()
    monkeypatch.setattr(
        batch_module, "load_artifacts",
        lambda: (StubModel(expected), 0.35)
    )
    result = batch_module.predict_batch(input_file, tmp_path / "unseen_predictions.csv")
    assert len(result) == len(data)
    assert result["predicted_status"].isin(["Yes", "No"]).all()

@pytest.mark.skipif(
    sklearn.__version__ != "1.7.2",
    reason="Serialized estimator must be smoke-tested under pinned scikit-learn 1.7.2"
)
def test_serialized_artifact_smoke_test_under_pinned_version(tmp_path):
    result = batch_module.predict_batch(
        SAMPLE, tmp_path / "artifact_smoke_test.csv"
    )
    assert len(result) == 100
    assert result["churn_probability"].between(0, 1).all()
