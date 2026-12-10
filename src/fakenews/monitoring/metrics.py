"""Prometheus metrics for the API, exposed at ``/metrics``.

HTTP metrics (request count, duration by route and status) come from
prometheus-fastapi-instrumentator. The model metrics below are ours:

==================================  ========================================================
fakenews_predictions_total          predictions by label and model version (fake share)
fakenews_p_fake                     histogram of calibrated P(fake) (confidence distribution)
fakenews_model_latency_seconds      time inside the model per request, without HTTP overhead
fakenews_prediction_errors_total    rejected inputs and model failures, by reason
fakenews_feedback_total             feedback labels, by whether the prediction was correct
fakenews_model_info                 1, labelled with the serving model's version and format
==================================  ========================================================

Each app gets its own registry, so several apps (tests) can live in one process.
"""

from __future__ import annotations

from collections.abc import Sequence

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

P_FAKE_BUCKETS = tuple(round(0.05 * i, 2) for i in range(1, 21))  # 0.05 ... 1.0
LATENCY_BUCKETS = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


class ModelMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.predictions = Counter(
            "fakenews_predictions",
            "Predictions served, by label and model version",
            ["label", "model_version"],
            registry=r,
        )
        self.p_fake = Histogram(
            "fakenews_p_fake",
            "Calibrated probability that a title is fake",
            buckets=P_FAKE_BUCKETS,
            registry=r,
        )
        self.model_latency = Histogram(
            "fakenews_model_latency_seconds",
            "Seconds spent in the model per request (cleaning, scoring, calibration)",
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.errors = Counter(
            "fakenews_prediction_errors",
            "Prediction requests that failed, by reason",
            ["reason"],
            registry=r,
        )
        self.feedback = Counter(
            "fakenews_feedback",
            "Feedback labels received, by whether the served prediction was correct",
            ["correct"],
            registry=r,
        )
        self.model_info = Gauge(
            "fakenews_model_info",
            "The serving model (value is always 1)",
            ["model_version", "format"],
            registry=r,
        )
        # Expose zero-valued series up front, so dashboards and alerts never see "no data".
        for reason in ("invalid_input", "model_error", "log_error"):
            self.errors.labels(reason=reason)
        for correct in ("true", "false"):
            self.feedback.labels(correct=correct)

    def set_model(self, model_version: str | None, fmt: str) -> None:
        self.model_info.labels(model_version=model_version or "unknown", format=fmt).set(1)

    def observe(
        self,
        labels: Sequence[str],
        p_fake: Sequence[float],
        model_version: str | None,
        seconds: float,
    ) -> None:
        version = model_version or "unknown"
        for label, p in zip(labels, p_fake, strict=True):
            self.predictions.labels(label=label, model_version=version).inc()
            self.p_fake.observe(p)
        self.model_latency.observe(seconds)
