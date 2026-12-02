"""Measure end-to-end batch CLI throughput, including process and artifact startup."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/inference/unseen_customers.csv")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    input_path = (ROOT / args.input).resolve()
    output_path = ROOT / "data" / "inference" / "benchmark_predictions.csv"
    import pandas as pd
    record_count = len(pd.read_csv(input_path))
    durations = []
    for run in range(args.runs):
        start = time.perf_counter()
        result = subprocess.run([
            sys.executable, str(ROOT / "serving" / "predict_batch.py"),
            "--input", str(input_path), "--output", str(output_path)
        ], capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        if result.returncode != 0:
            raise RuntimeError(result.stderr)
        durations.append(elapsed)
        print(f"Run {run + 1}: {elapsed:.4f} seconds")
    total_records = record_count * args.runs
    total_time = sum(durations)
    print(f"Records per batch: {record_count}")
    print(f"Total records: {total_records}")
    print(f"Total elapsed seconds: {total_time:.4f}")
    print(f"Mean batch seconds: {total_time / args.runs:.4f}")
    print(f"Throughput: {total_records / total_time:.2f} records/second")
    print("Note: includes process startup, model loading, CSV I/O and inference.")

if __name__ == "__main__":
    main()
