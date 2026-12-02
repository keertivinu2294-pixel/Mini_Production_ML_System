# Customer Churn Prediction – Mini Production ML System

**BITS Pilani WILP – MSc Data Science and AI**  
**Course:** Machine Learning Model Engineering  
**Student:** K. Keerthana Vinod  
**Student ID:** 2025EM1200246

## 1. Project overview

This repository implements an end-to-end customer churn classification workflow using the IBM Telco Customer Churn dataset. It includes data cleaning, stratified train/validation/test partitioning, train-only preprocessing, candidate model comparison, validation-based threshold selection, independent test evaluation, serialized artifacts, batch inference, robustness tests, throughput benchmarking and a drift-monitoring proposal.

## 2. Dataset and target

The dataset contains 7,043 customer records and 21 columns. `Churn` is the binary target (`No` = 0, `Yes` = 1). `customerID` is retained for output identification and excluded from model features. The raw dataset is stored at `data/raw/Telco-Customer-Churn.csv`.

Blank `TotalCharges` entries are converted to missing values and filled with zero because the identified records have zero tenure. Numerical and categorical imputers/transformations are included in the fitted pipeline.

## 3. Model development

Three candidates are compared: a prior-probability Dummy Classifier, class-weighted Logistic Regression, and class-weighted Random Forest. The Logistic Regression pipeline is selected. The classification threshold is selected by maximising F1 on the validation partition; the test partition is held out for final evaluation. Preprocessing is fitted inside each model pipeline using training data only.

Recorded test results from the completed notebook:

| Metric | Test result |
|---|---:|
| Accuracy | 76.44% |
| Precision | 54.12% |
| Recall | 74.73% |
| F1-score | 0.6278 |
| ROC-AUC | 0.8447 |
| PR-AUC | 0.6588 |

## 4. Environment setup

Use Python 3.13.7 and the exact pinned package versions in `requirements.txt`. Scikit-learn model persistence is version-sensitive: load the supplied `.joblib` artifact using the pinned scikit-learn version (1.7.2). Re-training with the supplied scripts regenerates the artifacts in the matching environment.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Reproduce data preparation, training and evaluation

Run commands from the repository root:

```bash
python -m src.train
python -m src.evaluate
```

`src/data_pipeline.py` contains data ingestion, cleaning, target separation and the reproducible 70/15/15 stratified split. `src/train.py` fits the preprocessing/model pipelines, compares the candidate models, selects the threshold using validation F1, evaluates the test partition and writes the model, threshold and metrics to `artifacts/`. `src/evaluate.py` independently reloads the exported model and reports held-out test metrics.

The exploratory notebook is `notebooks/01_Data_Understanding.ipynb`.

## 6. Batch inference

`serving/predict_batch.py` is the standalone batch CLI. It accepts an input CSV containing `customerID` and the model's expected feature columns, and writes IDs, churn probabilities and churn labels.

```bash
python serving/predict_batch.py --input data/inference/unseen_customers.csv --output data/inference/churn_predictions.csv
```

The script validates the input file, rejects missing required columns, converts numeric fields safely, supports unseen categories through `OneHotEncoder(handle_unknown="ignore")`, logs success/failure, and exits with an error for malformed inputs.

## 7. Tests and benchmark

Run the automated integration tests:

```bash
pytest -q
```

The tests cover successful batch output, rejection of missing required features, and handling of unseen categorical values.

Run the empirical batch benchmark:

```bash
python serving/benchmark.py --runs 5
```

The original completed notebook measured 42.34 records/second over five runs of 100 records. This measurement includes process startup, artifact loading, CSV input/output and inference. Re-run the benchmark on the machine used for evaluation; throughput is environment-dependent.

## 8. Operational monitoring

Feature drift was examined using Population Stability Index (PSI) and the Kolmogorov–Smirnov two-sample test. In the notebook's 100-record sample, numerical `TotalCharges` had PSI 0.2139; categorical feature PSI values were below 0.1. These are sample observations, not a claim of production drift.

Proposed monitoring thresholds: PSI below 0.1 (low), 0.1–0.2 (moderate), above 0.2 (investigate); alert if batch throughput falls below the project threshold of 30 records/second; investigate unexpected inference errors; and compare PR-AUC against the test baseline when delayed labels become available. Retraining should follow investigation and evidence of sustained drift/performance decline, not a PSI alert alone.

## 9. Repository structure

```text
Mini_Production_ML_System/
├── data/
│   ├── raw/
│   └── inference/
├── notebooks/
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   └── evaluate.py
├── serving/
│   ├── predict_batch.py
│   └── benchmark.py
├── artifacts/
├── tests/
│   └── test_batch_inference.py
├── reports/
├── README.md
├── requirements.txt
└── .gitignore
```

## 10. Code repository

**GitHub:** https://github.com/keertivinu2294-pixel/Mini_Production_ML_System

The repository URL above should be kept public and included as a clickable link on the PDF title page and in the report's repository section.
