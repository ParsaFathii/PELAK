"""FastAPI service tests (TestClient — no network, no server)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402
from pelak import PelakEngine  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    engine = PelakEngine.default()
    return TestClient(create_app(engine=engine))


@pytest.fixture(scope="module")
def sample_png_bytes() -> bytes:
    scene = np.full((240, 320, 3), 90, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", scene)
    assert ok
    return buf.tobytes()


@pytest.mark.integration
class TestHealthEndpoints:
    def test_health(self, client: TestClient) -> None:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_version(self, client: TestClient) -> None:
        response = client.get("/api/v1/version")
        assert response.status_code == 200
        assert "version" in response.json()

    def test_models(self, client: TestClient) -> None:
        response = client.get("/api/v1/models")
        assert response.status_code == 200
        body = response.json()
        assert body["detector"] == "classical"
        assert "runtime" in body


@pytest.mark.integration
class TestPredictImage:
    def test_predict_ok(self, client: TestClient, sample_png_bytes: bytes) -> None:
        response = client.post(
            "/api/v1/predict/image",
            files={"file": ("x.png", sample_png_bytes, "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["results"] == []
        assert "api" in body

    def test_rejects_garbage(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/predict/image",
            files={"file": ("x.txt", b"this is not an image", "text/plain")},
        )
        assert response.status_code == 415

    def test_rejects_empty(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/predict/image",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert response.status_code in (400, 415)


@pytest.mark.integration
class TestMetricsEndpoint:
    def test_prometheus_text(self, client: TestClient, sample_png_bytes: bytes) -> None:
        client.post(
            "/api/v1/predict/image",
            files={"file": ("x.png", sample_png_bytes, "image/png")},
        )
        response = client.get("/api/v1/metrics")
        assert response.status_code == 200
        assert "pelak_requests_total" in response.text
