"""The HTTP layer with a fake scorer: no torch, runs in CI."""

from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fakenews.api.app import create_app
from fakenews.api.schemas import RAW_MAX_CHARS
from fakenews.api.settings import ServingSettings
from fakenews.inference import Predictor
from fakenews.inference.predictor import MAX_CHARS
from tests.inference.test_predictor import FakeScorer, metadata

SIGMOID_2 = 1 / (1 + np.exp(-2))


def make_client(**settings: object) -> TestClient:
    def loader(_: ServingSettings) -> Predictor:
        return Predictor(FakeScorer(), metadata(metrics={"test": {"macro_f1": 0.98}}))

    app = create_app(ServingSettings.model_validate(settings), loader=loader)
    return TestClient(app)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with make_client(max_batch=3) as c:  # `with` runs the lifespan (model load)
        yield c


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "model_version": "4"}


def test_metadata(client: TestClient) -> None:
    body = client.get("/metadata").json()
    assert body["model_version"] == "4"
    assert body["max_batch"] == 3
    assert body["max_chars"] == MAX_CHARS
    assert body["metrics"] == {"test": {"macro_f1": 0.98}}
    assert "not a fact checker" in body["intended_use"]


def test_predict(client: TestClient) -> None:
    r = client.post("/predict", json={"text": "Huge scandal in the capital"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "fake"
    assert body["p_fake"] == pytest.approx(SIGMOID_2)
    assert body["truncated"] is False
    assert body["model_version"] == "4"
    assert body["latency_ms"] >= 0


def test_batch_keeps_order(client: TestClient) -> None:
    r = client.post("/predict/batch", json={"texts": ["Budget passes", "scandal", "Rain"]})
    assert r.status_code == 200
    body = r.json()
    assert [p["label"] for p in body["predictions"]] == ["true", "fake", "true"]
    assert body["model_version"] == "4"


def test_batch_limit_from_settings(client: TestClient) -> None:
    r = client.post("/predict/batch", json={"texts": ["a", "b", "c", "d"]})
    assert r.status_code == 422
    assert r.json()["detail"] == "4 texts sent; the limit is 3 per request"


@pytest.mark.parametrize(
    "path, body",
    [
        ("/predict", {}),  # missing field
        ("/predict", {"text": ""}),  # empty
        ("/predict", {"text": "x" * (RAW_MAX_CHARS + 1)}),  # oversized payload
        ("/predict", {"text": "ok", "extra": 1}),  # unknown field
        ("/predict/batch", {"texts": []}),  # empty batch
        ("/predict/batch", {"texts": ["ok", ""]}),  # empty item
    ],
)
def test_schema_validation(client: TestClient, path: str, body: dict[str, object]) -> None:
    assert client.post(path, json=body).status_code == 422


def test_predictor_rules_become_422(client: TestClient) -> None:
    # Passes the schema but is empty after cleaning (whitespace only)
    r = client.post("/predict/batch", json={"texts": ["fine", "   "]})
    assert r.status_code == 422
    assert "position(s) [1]" in r.json()["detail"]
    # Under the raw limit but over MAX_CHARS after cleaning
    r = client.post("/predict", json={"text": "x" * (MAX_CHARS + 1)})
    assert r.status_code == 422
    assert "headlines" in r.json()["detail"]


def test_request_id_header(client: TestClient) -> None:
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert float(r.headers["X-Process-Time-Ms"]) >= 0
    assert len(client.get("/health").headers["X-Request-ID"]) == 32  # generated


def test_model_loads_once_at_startup() -> None:
    calls: list[ServingSettings] = []

    def loader(s: ServingSettings) -> Predictor:
        calls.append(s)
        return Predictor(FakeScorer(), metadata())

    with TestClient(create_app(ServingSettings(), loader=loader)) as c:
        for _ in range(3):
            c.post("/predict", json={"text": "hello"})
    assert len(calls) == 1


def test_failed_load_stops_startup() -> None:
    def loader(_: ServingSettings) -> Predictor:
        raise FileNotFoundError("no model")

    with pytest.raises(FileNotFoundError), TestClient(create_app(ServingSettings(), loader=loader)):
        pass


def test_settings_from_env() -> None:
    s = ServingSettings.from_env(
        {
            "FAKENEWS_MODEL_SOURCE": "outputs/merged/v4",
            "FAKENEWS_DEVICE": "cpu",
            "FAKENEWS_TORCH_THREADS": "2",
            "FAKENEWS_MAX_BATCH": "",  # empty means default
            "UNRELATED": "x",
        }
    )
    assert s.model_source == "outputs/merged/v4"
    assert s.device == "cpu"
    assert s.torch_threads == 2
    assert s.max_batch == 16
    with pytest.raises(ValueError):
        ServingSettings.from_env({"FAKENEWS_DEVICE": "tpu"})
