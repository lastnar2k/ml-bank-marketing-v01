"""Согласованность API с сохранённой моделью и схемой входных данных."""

import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlproject.api import EXAMPLE, Features, app

pytestmark = pytest.mark.api


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.delenv("PREDICTION_LOG", raising=False)
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_predict_returns_probability(client, model_path):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    expected = joblib.load(model_path).predict_proba(pd.DataFrame([EXAMPLE]))[0, 1]
    assert 0.0 <= body["probability"] <= 1.0
    assert body["probability"] == pytest.approx(expected)
    assert body["prediction"] == int(expected >= 0.20)
    assert body["model_version"] == client.get("/health").json()["model_version"]


@pytest.mark.parametrize("change", [
    {"balance": "400"}, {"campaign": 0}, {"previous": 1}, {"poutcome": "success"},
    {"day": 30, "month": "feb"}, {"duration": 120}, {"contact": "email"}, {"y": 1},
])
def test_bad_inputs(client, change):
    assert client.post("/predict", json=EXAMPLE | change).status_code == 422


def test_missing_field(client):
    assert client.post("/predict", json={}).status_code == 422


def test_repeat_and_timing(client):
    a = client.post("/predict", json=EXAMPLE)
    b = client.post("/predict", json=EXAMPLE)
    assert a.json() == b.json()
    assert float(a.headers["X-Process-Time-Ms"]) >= 0


def test_log_only_valid_requests(client, tmp_path, monkeypatch):
    logfile = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(logfile))
    client.post("/predict", json=EXAMPLE | {"phone": "forbidden"})
    assert not logfile.exists()
    result = client.post("/predict", json=EXAMPLE).json()
    record = json.loads(logfile.read_text())
    assert record["model_version"] == result["model_version"]
    assert record["latency_ms"] >= 0
    assert set(record) == set(EXAMPLE) | set(result) | {"latency_ms", "ts"}


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.joblib"))
    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=EXAMPLE).status_code == 503


def test_schema_covers_sample(sample_df):
    for item in sample_df.drop(columns=["row_id", "y"]).to_dict("records"):
        Features.model_validate(item)
