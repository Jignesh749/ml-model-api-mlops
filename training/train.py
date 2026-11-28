"""Train the churn model and save it with metadata (version, metrics, training-data stats).

Usage:  python -m training.train
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/Churn_Modelling.csv"
DATA_PATH = ROOT / "data" / "churn.csv"
MODEL_DIR = ROOT / "models"

NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary", "HasCrCard", "IsActiveMember"]
CATEGORICAL = ["Geography", "Gender"]
FEATURES = NUMERIC + CATEGORICAL


def load() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def build_pipeline() -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, eval_metric="auc", random_state=42)
    return Pipeline([("prep", prep), ("clf", clf)])


def main():
    df = load()
    X, y = df[FEATURES], df["Exited"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = build_pipeline().fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])

    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    meta = {
        "model_version": version,
        "algorithm": "XGBoost",
        "features": FEATURES,
        "test_roc_auc": round(float(auc), 4),
        "trained_rows": len(X_tr),
        # reference sample for drift monitoring
        "reference_stats": {c: X_tr[c].describe().round(3).to_dict() for c in NUMERIC},
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    X_tr.sample(2000, random_state=0).to_csv(MODEL_DIR / "reference_sample.csv", index=False)
    print(f"Saved model {version}, test ROC-AUC {auc:.3f}")


if __name__ == "__main__":
    main()
