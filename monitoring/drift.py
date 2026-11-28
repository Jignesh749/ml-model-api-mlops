"""Data-drift report: compare live prediction inputs with the training reference using PSI.

PSI < 0.1 = stable, 0.1-0.25 = moderate shift, > 0.25 = significant drift (retrain).

Usage:  python -m monitoring.drift [--live logs/predictions.jsonl]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature
        edges = np.array([-np.inf, np.median(reference), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    numeric = reference.select_dtypes("number").columns
    rows = []
    for c in numeric:
        v = psi(reference[c].values, current[c].values)
        status = "stable" if v < 0.1 else "moderate" if v < 0.25 else "DRIFT"
        rows.append({"feature": c, "psi": round(v, 3), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default=str(ROOT / "logs" / "predictions.jsonl"))
    args = ap.parse_args()
    ref = pd.read_csv(ROOT / "models" / "reference_sample.csv")
    cur = pd.DataFrame([json.loads(l) for l in Path(args.live).read_text().splitlines()])
    report = drift_report(ref, cur[ref.columns])
    print(report.to_string(index=False))
    if (report.status == "DRIFT").any():
        print("\nDrift detected: schedule retraining.")


if __name__ == "__main__":
    main()
