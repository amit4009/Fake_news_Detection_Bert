"""Metrics, prediction log and feedback through the HTTP layer (fake scorer, no torch)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fakenews.api.app import create_app
from fakenews.api.settings import ServingSettings
from fakenews.inference import Predictor
from fakenews.monitoring.store import PredictionStore, read_predictions
from tests.inference.test_predictor import FakeScorer, metadata


def make_client(**settings: object) -> TestClient:
    def loader(_: ServingSettings) -> Predictor:
        return Predictor(FakeScorer(), metadata())

    return TestClient(create_app(ServingSettings.model_validate(settings), loader=loader))


def metric(text: str, name: str) -> float:
    """Value of one sample line, e.g. 'fakenews_predictions_total{label="fake",...}'."""
    for line in text.splitlines():
        sample, _, value = line.rpartition(" ")
        if sample == name:
            return float(value)
    raise AssertionError(f"{name} not in /metrics")


def test_metrics_count_predictions_and_errors() -> None:
    with make_client() as client:
        client.post("/predict", json={"text": "Huge scandal"})
        client.post("/predict/batch", json={"texts": ["Budget passes", "scandal"]})
        client.post("/predict", json={"text": "   "})  # empty after cleaning: 422
        body = client.get("/metrics").text
    assert metric(body, 'fakenews_predictions_total{label="fake",model_version="4"}') == 2
    assert metric(body, 'fakenews_predictions_total{label="true",model_version="4"}') == 1
    assert metric(body, "fakenews_p_fake_count") == 3
    assert metric(body, "fakenews_model_latency_seconds_count") == 2
    assert metric(body, 'fakenews_prediction_errors_total{reason="invalid_input"}') == 1
    assert metric(body, 'fakenews_prediction_errors_total{reason="model_error"}') == 0
    assert metric(body, 'fakenews_model_info{format="adapter",model_version="4"}') == 1
    assert 'http_requests_total{handler="/predict",method="POST",status="2xx"}' in body
    assert 'handler="/metrics"' not in body
    # fine latency buckets per route, not the instrumentator's default (0.1, 0.5, 1)
    assert 'http_request_duration_seconds_bucket{handler="/predict",le="0.2"' in body


def test_each_app_has_its_own_registry() -> None:
    for _ in range(2):  # a shared default registry would raise "Duplicated timeseries"
        with make_client() as client:
            assert client.get("/metrics").status_code == 200


def test_predictions_are_logged_with_ids(tmp_path: Path) -> None:
    db = tmp_path / "log.db"
    with make_client(prediction_db=str(db)) as client:
        r = client.post(
            "/predict/batch",
            json={"texts": ["Budget passes", "scandal"]},
            headers={"X-Traffic-Tag": "replay:test", "X-Request-ID": "req-1"},
        )
        ids = [p["prediction_id"] for p in r.json()["predictions"]]
    df = read_predictions(db)
    assert df["prediction_id"].tolist() == ids
    assert df["label"].tolist() == ["true", "fake"]
    assert df["tag"].eq("replay:test").all() and df["request_id"].eq("req-1").all()
    assert df["text"].isna().all()  # raw text is opt-in


def test_raw_text_logging_opt_in(tmp_path: Path) -> None:
    db = tmp_path / "log.db"
    with make_client(prediction_db=str(db), log_raw_text=True) as client:
        client.post("/predict", json={"text": "Budget passes"})
    assert read_predictions(db)["text"].tolist() == ["Budget passes"]


def test_feedback_flow(tmp_path: Path) -> None:
    db = tmp_path / "log.db"
    with make_client(prediction_db=str(db)) as client:
        pid = client.post("/predict", json={"text": "scandal"}).json()["prediction_id"]
        r = client.post("/feedback", json={"prediction_id": pid, "label": "true"})
        assert r.status_code == 201
        assert r.json() == {"prediction_id": pid, "predicted": "fake", "correct": False}
        missing = client.post("/feedback", json={"prediction_id": "nope", "label": "true"})
        assert missing.status_code == 404
        body = client.get("/metrics").text
    assert metric(body, 'fakenews_feedback_total{correct="false"}') == 1
    assert read_predictions(db)["true_label"].tolist() == ["true"]


def test_feedback_without_log_is_503() -> None:
    with make_client() as client:
        r = client.post("/feedback", json={"prediction_id": "x", "label": "fake"})
    assert r.status_code == 503
    assert "FAKENEWS_PREDICTION_DB" in r.json()["detail"]


def test_log_failure_does_not_fail_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(PredictionStore, "log", broken)
    with make_client(prediction_db=str(tmp_path / "log.db")) as client:
        r = client.post("/predict", json={"text": "Budget passes"})
        body = client.get("/metrics").text
    assert r.status_code == 200
    assert metric(body, 'fakenews_prediction_errors_total{reason="log_error"}') == 1


def test_model_error_is_counted_and_logged_as_500() -> None:
    class Broken(FakeScorer):
        def logits(self, texts):  # type: ignore[no-untyped-def]
            raise RuntimeError("out of memory")

    app = create_app(ServingSettings(), loader=lambda _: Predictor(Broken(), metadata()))
    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.post("/predict", json={"text": "Budget passes"})
        body = client.get("/metrics").text
    assert r.status_code == 500
    assert metric(body, 'fakenews_prediction_errors_total{reason="model_error"}') == 1
