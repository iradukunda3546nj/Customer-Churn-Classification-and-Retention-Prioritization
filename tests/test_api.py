"""Tests for the FastAPI deployment (app/main.py), using FastAPI's in-process TestClient."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.data import load_split
from src.inference import ChurnModel


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the startup hook, which loads the saved model once
        yield c


@pytest.fixture(scope="module")
def test_records() -> list[dict]:
    """Three raw held-out customers, as JSON records (Churn removed)."""
    raw = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv", dtype=str,
                      keep_default_na=False)
    _, test = load_split()
    rows = raw[raw["customerID"].isin(test["customerID"].head(3))].drop(columns="Churn")
    records = rows.to_dict("records")
    for r in records:
        r["SeniorCitizen"] = int(r["SeniorCitizen"])
        r["tenure"] = int(r["tenure"])
        r["MonthlyCharges"] = float(r["MonthlyCharges"])
        r["TotalCharges"] = float(r["TotalCharges"]) if r["TotalCharges"].strip() else None
    return records


def test_root_and_health(client):
    assert "POST /predict" in client.get("/").json()["endpoints"]
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["model_version"] == "1.2.0"
    assert h["threshold"] == pytest.approx(0.37320123964021956)


def test_predict_matches_the_saved_model(client, test_records):
    model = ChurnModel.load()
    expected = model.score(pd.DataFrame(test_records).fillna("")).set_index("customerID")
    for record in test_records:
        body = client.post("/predict", json=record).json()
        exp = expected.loc[record["customerID"]]
        assert body["churn_risk"] == pytest.approx(exp["churn_risk"], abs=1e-6)
        assert body["flagged"] == bool(exp["flagged"])
        assert len(body["explanation"]) == 5


def test_model_is_loaded_once_not_per_request(client, test_records):
    service = client.app.state.service
    client.post("/predict", json=test_records[0])
    client.post("/predict", json=test_records[1])
    assert client.app.state.service is service


def test_invalid_category_and_inconsistent_services_are_rejected(client, test_records):
    bad = dict(test_records[0], Contract="Weekly", InternetService="No")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    issues = r.json()["detail"]["issues"]
    assert any("'Contract' has invalid value 'Weekly'" in i for i in issues)
    assert any("must be 'No internet service'" in i for i in issues)


def test_wrong_type_and_missing_field_are_rejected(client, test_records):
    bad = dict(test_records[0], tenure="ten")
    del bad["PaymentMethod"]
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    fields = {e["loc"][-1] for e in r.json()["detail"]}
    assert {"tenure", "PaymentMethod"} <= fields


def test_blank_total_charges_only_for_new_customers(client, test_records):
    new = dict(test_records[0], tenure=0, TotalCharges=None)
    assert client.post("/predict", json=new).status_code == 200
    old = dict(test_records[0], tenure=5, TotalCharges=None)
    assert client.post("/predict", json=old).status_code == 422


def test_batch_ranks_and_applies_capacity(client, test_records):
    r = client.post("/predict/batch", json={"customers": test_records, "capacity": 2})
    body = r.json()
    assert r.status_code == 200 and body["n_scored"] == 3 and len(body["predictions"]) == 2
    risks = [p["churn_risk"] for p in body["predictions"]]
    assert risks == sorted(risks, reverse=True)
    dup = client.post("/predict/batch", json={"customers": [test_records[0]] * 2})
    assert dup.status_code == 422
