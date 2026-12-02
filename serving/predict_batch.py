import pandas as pd
import numpy as np
import joblib
import json
import logging
import argparse

from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Artifact paths
MODEL_PATH = BASE_DIR / "artifacts" / "logistic_churn_pipeline.joblib"
THRESHOLD_PATH = BASE_DIR / "artifacts" / "classification_threshold.json"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# Load trained model and threshold
def load_artifacts():

    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        config = json.load(file)

    threshold = config["threshold"]

    return model, threshold


# Batch prediction function
def predict_batch(input_file, output_file):

    try:
        model, threshold = load_artifacts()

        input_path = Path(input_file)
        if not input_path.is_absolute():
            input_path = (BASE_DIR / input_path).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        data = pd.read_csv(input_path)

        if data.empty:
            raise ValueError("Input dataset is empty.")

        if "customerID" not in data.columns:
            raise ValueError("customerID column is missing.")

        customer_ids = data["customerID"]

        expected_features = list(model.feature_names_in_)

        missing_features = [
            col for col in expected_features
            if col not in data.columns
        ]

        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")

        X_input = data[expected_features].copy()

        numeric_columns = [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        for col in numeric_columns:
            X_input[col] = pd.to_numeric(
                X_input[col],
                errors="coerce"
            )

        probabilities = model.predict_proba(X_input)[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        output = pd.DataFrame({
            "customerID": customer_ids,
            "churn_probability": probabilities,
            "churn_prediction": predictions,
            "predicted_status": np.where(
                predictions == 1, "Yes", "No"
            )
        })

        output_path = Path(output_file)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output.to_csv(output_path, index=False)

        logger.info("Batch inference completed successfully.")
        logger.info("Records processed: %d", len(output))
        logger.info("Output saved to: %s", output_path)

        return output

    except Exception:
        logger.exception("Batch inference failed.")
        raise


# Command-line execution
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Customer Churn Batch Prediction"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    predict_batch(args.input, args.output)