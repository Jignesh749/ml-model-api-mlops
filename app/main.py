"""FastAPI service for the churn model.

Run locally:  uvicorn app.main:app --reload     then open http://localhost:8000/docs
"""
import json
import logging
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from .schemas import BatchRequest, Customer, Prediction

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
LOG_PATH = ROOT / "logs" / "predictions.jsonl"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn-api")

app = FastAPI(title="Churn Prediction API", version="1.0.0",
              description="Scores bank customers for churn risk. See /docs for the interactive schema.")
state: dict = {}


def load_model():
    if "model" not in state:
        if not (MODEL_DIR / "model.joblib").exists():
            raise HTTPException(503, "Model not trained yet. Run: python -m training.train")
        state["model"] = joblib.load(MODEL_DIR / "model.joblib")
        state["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    return state["model"], state["meta"]


def band(p: float) -> str:
    return "high" if p >= 0.5 else "medium" if p >= 0.25 else "low"


def _log(rows: list[dict], probs: list[float], version: str):
    LOG_PATH.parent.mkdir(exist_ok=True)
    with LOG_PATH.open("a") as f:
        for r, p in zip(rows, probs):
            f.write(json.dumps({**r, "churn_probability": p, "model_version": version, "ts": time.time()}) + "\n")


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


@app.get("/health")
def health():
    _, meta = load_model()
    return {"status": "ok", "model_version": meta["model_version"], "test_roc_auc": meta["test_roc_auc"]}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    model, meta = load_model()
    row = customer.model_dump()
    p = float(model.predict_proba(pd.DataFrame([row])[meta["features"]])[0, 1])
    _log([row], [p], meta["model_version"])
    return Prediction(churn_probability=round(p, 4), risk_band=band(p), model_version=meta["model_version"])


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    model, meta = load_model()
    rows = [c.model_dump() for c in req.customers]
    probs = model.predict_proba(pd.DataFrame(rows)[meta["features"]])[:, 1].tolist()
    _log(rows, probs, meta["model_version"])
    log.info("Scored batch of %d", len(rows))
    return [Prediction(churn_probability=round(p, 4), risk_band=band(p), model_version=meta["model_version"]) for p in probs]
