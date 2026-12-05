
"""Integration tests for the EnergySpike LK prediction API."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from fastapi.testclient import TestClient

from app.main import app


ROOT = Path(__file__).resolve().parents[1]

VALID_INPUT = {
    "lag_1": 110,
    "lag_2": 100,
    "lag_3": 90,
    "target_month": 1,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()

    metadata = json.loads(
        (ROOT / "models/model_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert data["status"] == "healthy"
    assert data["model_version"] == metadata["model_version"]
    assert data["model_sha256"] == metadata["model_sha256"]


def test_version_endpoint(client):
    response = client.get("/version")
    assert response.status_code == 200

    data = response.json()

    assert data["model"] == "catboost"
    assert data["version"] == "1.0.0"


def test_valid_prediction(client):
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["surge_score"] <= 1
    assert data["historical_average_kwh"] == pytest.approx(100)
    assert data["surge_threshold_kwh"] == pytest.approx(130)
    assert data["recent_change_kwh"] == pytest.approx(10)

    assert data["surge_warning"] == (
        data["surge_score"] >= data["decision_threshold"]
    )


def test_zero_consumption(client):
    response = client.post(
        "/predict",
        json={
            "lag_1": 0,
            "lag_2": 0,
            "lag_3": 0,
            "target_month": 6,
        },
    )

    assert response.status_code == 200
    assert response.json()["surge_threshold_kwh"] == pytest.approx(20)


@pytest.mark.parametrize(
    "field,value",
    [
        ("lag_1", -10),
        ("lag_2", -5),
        ("lag_3", -1),
        ("target_month", 0),
        ("target_month", 13),
    ],
)
def test_invalid_input(client, field, value):
    payload = VALID_INPUT.copy()
    payload[field] = value

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_missing_input(client):
    payload = VALID_INPUT.copy()
    del payload["lag_1"]

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_training_serving_parity(client):
    """Verify API prediction matches direct model inference."""

    metadata = json.loads(
        (ROOT / "models/model_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    features = pd.read_parquet(
        ROOT / "data/processed/historical_features.parquet"
    )

    sample = features.loc[features["split"] == "train"].iloc[0]

    payload = {
        "lag_1": float(sample["lag_1"]),
        "lag_2": float(sample["lag_2"]),
        "lag_3": float(sample["lag_3"]),
        "target_month": int(sample["target_month"].month),
    }

    model = CatBoostClassifier()
    model.load_model(str(ROOT / "models/model.cbm"))

    X = pd.DataFrame(
        [sample[metadata["features"]].astype(float)],
        columns=metadata["features"],
    )

    expected_score = model.predict_proba(X)[0, 1]

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    assert np.isclose(
        response.json()["surge_score"],
        expected_score,
        rtol=1e-9,
        atol=1e-10,
    )
