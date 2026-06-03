"""Tests for the FastAPI service via Starlette's TestClient.

These load the real Production model at startup (lifespan), so they **skip
cleanly** if no GreenVision model is registered locally (e.g. on a fresh clone
before training).
"""

import io

import pytest
from PIL import Image


def _jpeg_bytes(color=(0, 128, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    try:
        from fastapi.testclient import TestClient

        from greenvision.serve import app

        with TestClient(app) as test_client:  # enters lifespan -> loads model
            yield test_client
    except Exception as exc:  # model not registered / deps missing
        pytest.skip(f"Serving model unavailable: {exc}")


def test_health(client):
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert body["num_classes"] == 39


def test_predict_schema(client):
    resp = client.post("/predict", files={"file": ("leaf.jpg", _jpeg_bytes(), "image/jpeg")})
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top_k"]) == 3
    assert body["disease"] == body["top_k"][0]["class"]  # top-1 leads top_k
    assert "treatment" in body and "disclaimer" in body
    assert set(body["treatment"]) >= {"description", "treatment", "urgency", "source"}


def test_predict_is_deterministic(client):
    img = _jpeg_bytes((40, 90, 30))
    a = client.post("/predict", files={"file": ("a.jpg", img, "image/jpeg")}).json()
    b = client.post("/predict", files={"file": ("b.jpg", img, "image/jpeg")}).json()
    assert a["disease"] == b["disease"]
    assert a["confidence"] == pytest.approx(b["confidence"])


def test_predict_rejects_non_image(client):
    resp = client.post("/predict", files={"file": ("note.txt", b"not an image", "text/plain")})
    assert resp.status_code == 400


def test_metrics(client):
    body = client.get("/metrics").json()
    assert 0.0 <= body["test_accuracy"] <= 1.0
    assert body["num_classes"] == 39
    assert len(body["per_class"]) == 39
    assert {"class", "pretty", "f1", "support"} <= set(body["per_class"][0])


def test_confusion_matrix_image(client):
    resp = client.get("/metrics/confusion-matrix.png")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
