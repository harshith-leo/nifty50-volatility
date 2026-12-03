import json
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

with open("models/metadata.json") as f:
    meta = json.load(f)

VALID = {"features": {name: 0.01 for name in meta["features"]}}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_features_endpoint():
    r = client.get("/features")
    assert r.status_code == 200
    assert r.json()["features"] == meta["features"]


def test_predict_valid():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["high_vol_probability"] <= 1
    assert body["regime"] in ("HIGH", "LOW")


def test_predict_missing_feature():
    partial = dict(VALID["features"])
    partial.pop(meta["features"][0])
    r = client.post("/predict", json={"features": partial})
    assert r.status_code == 422


def test_predict_empty_features():
    r = client.post("/predict", json={"features": {}})
    assert r.status_code == 422


def test_predict_wrong_type():
    bad = dict(VALID["features"])
    bad[meta["features"][0]] = "abc"
    r = client.post("/predict", json={"features": bad})
    assert r.status_code == 422