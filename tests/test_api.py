"""Tests for BASENJI FastAPI service."""

import os

os.environ["ANIMA_BACKEND"] = "cpu"

from fastapi.testclient import TestClient

from anima_basenji.api import app


client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["module"] == "BASENJI"


def test_ready():
    r = client.get("/ready")
    assert r.status_code == 200
    data = r.json()
    assert data["ready"] is True
    assert data["backend"] in {"cpu", "cuda", "mlx"}


def test_predict_synthetic():
    r = client.post("/predict", json={"source": "synthetic"})
    assert r.status_code == 200
    data = r.json()
    assert data["source_mode"] == "synthetic"
    assert data["num_events"] > 0
    assert len(data["logits_shape"]) >= 2
