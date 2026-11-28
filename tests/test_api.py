import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from monitoring.drift import drift_report, psi

CUSTOMER = {"CreditScore": 600, "Geography": "Germany", "Gender": "Female", "Age": 55, "Tenure": 2,
            "Balance": 120000.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 90000.0}


@pytest.fixture(scope="session")
def client():
    from training.train import MODEL_DIR, main
    if not (MODEL_DIR / "model.joblib").exists():
        main()
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_probability(client):
    r = client.post("/predict", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_band"] in {"low", "medium", "high"}
    assert "X-Process-Time-ms" in r.headers


def test_high_risk_profile_scores_higher_than_low_risk(client):
    low = {**CUSTOMER, "Age": 30, "Geography": "France", "NumOfProducts": 2, "IsActiveMember": 1, "Balance": 0.0}
    p_high = client.post("/predict", json=CUSTOMER).json()["churn_probability"]
    p_low = client.post("/predict", json=low).json()["churn_probability"]
    assert p_high > p_low


def test_validation_rejects_bad_input(client):
    assert client.post("/predict", json={**CUSTOMER, "Age": 7}).status_code == 422
    assert client.post("/predict", json={**CUSTOMER, "Geography": "Mars"}).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [CUSTOMER] * 5})
    assert r.status_code == 200 and len(r.json()) == 5


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.1
    assert psi(ref, rng.normal(1.5, 1, 5000)) > 0.25
    rep = drift_report(pd.DataFrame({"a": ref}), pd.DataFrame({"a": rng.normal(1.5, 1, 5000)}))
    assert rep.status.iloc[0] == "DRIFT"
