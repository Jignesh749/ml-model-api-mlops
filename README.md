# ML Model API with MLOps: Serving, Testing, CI/CD and Drift Monitoring

Takes a trained churn model from notebook to production-style service: a validated **FastAPI** REST API, a **Docker** image, **GitHub Actions** CI that trains, tests and smoke-tests the container, prediction logging, and **data-drift monitoring** that signals when to retrain.

```
 training/train.py ──► models/model.joblib + metadata.json (version, AUC, reference sample)
                               │
                               ▼
 client ──HTTP──► FastAPI app ──► /predict, /predict/batch, /health
                     │   (Pydantic validation, latency header, JSONL prediction log)
                     ▼
               logs/predictions.jsonl ──► monitoring/drift.py (PSI per feature) ──► "retrain?" alert
 GitHub Actions: lint (ruff) → train → pytest → docker build → container smoke test
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check + model version and test AUC |
| POST | `/predict` | Score one customer → churn probability, risk band, model version |
| POST | `/predict/batch` | Score up to 1,000 customers in one call |
| GET | `/docs` | Interactive Swagger UI (auto-generated) |

Example:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "CreditScore": 600, "Geography": "Germany", "Gender": "Female", "Age": 55, "Tenure": 2,
  "Balance": 120000, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 90000}'
# {"churn_probability": 0.9372, "risk_band": "high", "model_version": "202611272224"}
```

Invalid input (age 7, unknown country, too many products) returns **HTTP 422** with a clear message instead of a silent bad prediction.

## Model

XGBoost churn classifier trained on the public 10,000-customer bank churn dataset. **Test ROC-AUC: 0.867.** Every saved model gets a timestamp version, metrics and a 2,000-row reference sample used for drift checks.

## Drift monitoring

`monitoring/drift.py` compares live request features with the training reference using the **Population Stability Index (PSI)**: below 0.1 is stable, 0.1–0.25 is moderate, and above 0.25 means retrain.

Demo: I sent 1,500 requests whose customers were 12 years older and had 40% higher balances than the training data.

| Feature | PSI | Status |
|---|---|---|
| Age | 2.166 | DRIFT |
| Balance | 0.804 | DRIFT |
| Tenure | 0.014 | stable |
| EstimatedSalary | 0.011 | stable |
| CreditScore | 0.004 | stable |

The monitor flags exactly the two shifted features and recommends retraining.

## Run it

```bash
pip install -r requirements.txt
make train      # python -m training.train
make serve      # uvicorn app.main:app --reload  -> http://localhost:8000/docs
make test       # 6 tests: health, prediction, ranking sanity, validation, batch, PSI
make drift      # drift report from logs/predictions.jsonl

# or with Docker
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request: lint with ruff, train the model, run pytest, build the Docker image, start the container and hit `/health`.

## What I'd add in production

A model registry (MLflow) instead of train-at-build, auth and rate limiting, Prometheus metrics, scheduled drift jobs, and canary releases for new model versions.

## Tech stack

Python · FastAPI · Pydantic · XGBoost · scikit-learn · Docker · GitHub Actions · pytest · ruff

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
