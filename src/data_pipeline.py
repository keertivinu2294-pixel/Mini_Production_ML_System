"""Data ingestion, cleaning, feature separation and leakage-free splitting."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"

NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

def load_and_clean_data(data_path=DEFAULT_DATA_PATH):
    """Load the Telco dataset and apply the documented TotalCharges cleaning."""
    data = pd.read_csv(data_path)
    required = {"customerID", "Churn", *NUMERIC_COLUMNS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    data = data.copy()
    data["TotalCharges"] = data["TotalCharges"].replace(r"^\\s*$", pd.NA, regex=True)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    # The blank TotalCharges rows correspond to customers with tenure=0.
    data["TotalCharges"] = data["TotalCharges"].fillna(0)
    return data

def make_features_target(data):
    """Exclude the identifier and target from predictors; encode churn as 0/1."""
    if "Churn" not in data or "customerID" not in data:
        raise ValueError("Input must contain Churn and customerID columns.")
    X = data.drop(columns=["Churn", "customerID"])
    y = data["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn contains values other than 'No' and 'Yes'.")
    return X, y.astype(int)

def stratified_split(X, y, random_state=42):
    """Return the same 70/15/15 stratified split used in the notebook."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
