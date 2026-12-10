"""Tests de l'API : python -m pytest tests -q (depuis la racine du depot)."""
import copy
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app

EXAMPLE = json.loads((Path(__file__).resolve().parents[1] / "api" / "examples"
                      / "predict_request.json").read_text(encoding="utf-8"))
STATIONS = ["Aotizhongxin", "Changping", "Dingling"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # declenche le chargement des modeles (lifespan)
        yield c


def payload(**changes):
    p = copy.deepcopy(EXAMPLE)
    p.update(changes)
    return p


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["stations"] == STATIONS
    assert body["features"] == ["pm25", "pm10", "temperature", "humidity"]
    assert body["default_model"] in body["available_models"]


def test_predict_nominal(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["cycle"] == 1 and body["horizon_hours"] == 1 and body["unit"] == "ug/m3"
    assert [p["station"] for p in body["predictions"]] == STATIONS
    for p in body["predictions"]:
        assert math.isfinite(p["pm25_next_hour"]) and p["pm25_next_hour"] >= 0


@pytest.mark.parametrize("model", ["mlp", "gcn", "gcn_skip"])
def test_each_model(client, model):
    r = client.post("/predict", json=payload(model=model))
    assert r.status_code == 200 and r.json()["model"] == model


def test_input_order_does_not_matter(client):
    a = client.post("/predict", json=EXAMPLE).json()["predictions"]
    shuffled = payload(stations=list(reversed(EXAMPLE["stations"])))
    b = client.post("/predict", json=shuffled).json()["predictions"]
    assert a == b  # sortie toujours dans l'ordre canonique des stations


def test_prediction_is_close_to_current_pm25(client):
    # PM2.5 a t+1 fortement correlee a PM2.5 a t : controle de coherence des unites
    preds = client.post("/predict", json=EXAMPLE).json()["predictions"]
    for p, s in zip(preds, EXAMPLE["stations"]):
        assert abs(p["pm25_next_hour"] - s["pm25"]) < 40


def test_missing_station(client):
    r = client.post("/predict", json=payload(stations=EXAMPLE["stations"][:2]))
    assert r.status_code == 422 and r.json()["detail"]["missing"] == ["Dingling"]


def test_unknown_station(client):
    stations = copy.deepcopy(EXAMPLE["stations"])
    stations[2]["name"] = "Dongsi"
    r = client.post("/predict", json=payload(stations=stations))
    assert r.status_code == 422 and r.json()["detail"]["unknown"] == ["Dongsi"]


def test_duplicate_station(client):
    stations = copy.deepcopy(EXAMPLE["stations"])
    stations[2]["name"] = "Changping"
    assert client.post("/predict", json=payload(stations=stations)).status_code == 422


def test_unknown_model(client):
    assert client.post("/predict", json=payload(model="xgboost")).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("pm25", -1.0), ("pm10", -5.0), ("humidity", 101.0), ("humidity", -1.0),
    ("temperature", 500.0), ("pm25", "abc"), ("pm25", None)])
def test_invalid_values_rejected(client, field, value):
    stations = copy.deepcopy(EXAMPLE["stations"])
    stations[0][field] = value
    assert client.post("/predict", json=payload(stations=stations)).status_code == 422


def test_nan_rejected(client):
    body = json.dumps(payload()).replace('"pm25": 45.0', '"pm25": NaN')
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_missing_field_rejected(client):
    stations = copy.deepcopy(EXAMPLE["stations"])
    del stations[1]["humidity"]
    assert client.post("/predict", json=payload(stations=stations)).status_code == 422


def test_cycle_is_optional(client):
    body = payload()
    del body["cycle"]
    r = client.post("/predict", json=body)
    assert r.status_code == 200 and r.json()["cycle"] is None
