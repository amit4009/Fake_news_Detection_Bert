"""FastAPI service around the shared ``Predictor``.

Run it with ``uv run poe serve`` (``uvicorn fakenews.api.app:create_app --factory``).

Design notes:

* The model loads **once**, in the lifespan hook, before the server accepts traffic. A failed
  load stops startup instead of serving errors.
* The loader is injectable. Tests pass a ``Predictor`` wrapping a fake scorer, so the whole HTTP
  layer is tested in CI without torch; only ``default_loader`` imports the training stack.
* Routes are plain ``def``: FastAPI runs them in its thread pool, so model calls never block the
  event loop. A lock lets one request use the model at a time; torch already spreads one forward
  pass over all its threads, and parallel passes would just compete for the same cores.
* All business rules (cleaning, length limits, temperature, threshold) stay in ``Predictor``, so
  the API, the CLI and the evaluation code give identical results.
* Monitoring (Phase 8): Prometheus metrics at ``/metrics``, and, when ``FAKENEWS_PREDICTION_DB``
  is set, every prediction is logged to SQLite with an id that ``POST /feedback`` can label.
  A failed log write never fails the prediction; it is counted and logged instead.
* A small single-page UI (``static/``) is served at ``/``. It only calls the public endpoints,
  so it adds no server logic; the page is served with a strict Content-Security-Policy.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from fakenews.api.schemas import (
    INTENDED_USE,
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetadataResponse,
    PredictionOut,
    PredictRequest,
    PredictResponse,
)
from fakenews.api.settings import ServingSettings
from fakenews.inference.predictor import MAX_CHARS, InvalidInputError, Prediction, Predictor
from fakenews.monitoring.metrics import LATENCY_BUCKETS, ModelMetrics
from fakenews.monitoring.store import LoggedPrediction, PredictionStore, UnknownPredictionError

logger = logging.getLogger("fakenews.api")

TAG_HEADER = "x-traffic-tag"  # optional label for logged traffic, e.g. "replay:val"

STATIC_DIR = Path(__file__).parent / "static"
# The UI uses only its own files and its own API: no inline code, no third-party origins.
UI_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

Loader = Callable[[ServingSettings], Predictor]


def default_loader(settings: ServingSettings) -> Predictor:
    """Load the real model (needs torch). Registry URIs read the project's MLflow store."""
    import torch

    from fakenews.inference.loading import load_predictor

    if settings.torch_threads is not None:
        torch.set_num_threads(settings.torch_threads)
    cache_dir = None
    if settings.model_source.startswith("models:/"):
        from fakenews.config import TrackingConfig
        from fakenews.tracking import configure  # imports MLflow
        from fakenews.utils import find_project_root

        root = find_project_root()
        configure(TrackingConfig(), root)
        cache_dir = root / "outputs" / "cache"
    return load_predictor(settings.model_source, device=settings.device, cache_dir=cache_dir)


class ModelService:
    """The loaded predictor, the lock that serializes access to it, and its monitoring."""

    def __init__(
        self,
        predictor: Predictor,
        settings: ServingSettings,
        metrics: ModelMetrics,
        store: PredictionStore | None = None,
    ) -> None:
        self.predictor = predictor
        self.settings = settings
        self.metrics = metrics
        self.store = store
        self._lock = threading.Lock()

    def predict(
        self, texts: list[str], *, request_id: str | None = None, tag: str | None = None
    ) -> list[tuple[str, Prediction]]:
        """Score texts; record metrics; log each prediction under a new id."""
        start = time.perf_counter()
        try:
            with self._lock:
                preds = self.predictor.predict(texts)
        except InvalidInputError:
            self.metrics.errors.labels(reason="invalid_input").inc()
            raise
        except Exception:
            self.metrics.errors.labels(reason="model_error").inc()
            raise
        self.metrics.observe(
            [p.label for p in preds],
            [p.p_fake for p in preds],
            self.predictor.metadata.model_version,
            time.perf_counter() - start,
        )
        ids = [uuid.uuid4().hex for _ in preds]
        if self.store is not None:
            try:
                self.store.log(
                    [
                        LoggedPrediction(
                            prediction_id=pid,
                            text=text,
                            p_fake=p.p_fake,
                            label=p.label,
                            truncated=p.truncated,
                            model_version=p.model_version,
                            latency_ms=p.latency_ms,
                        )
                        for pid, text, p in zip(ids, texts, preds, strict=True)
                    ],
                    request_id=request_id,
                    tag=tag,
                )
            except Exception:  # monitoring must never take the API down
                self.metrics.errors.labels(reason="log_error").inc()
                logger.exception(json.dumps({"event": "prediction_log_failed"}))
        return list(zip(ids, preds, strict=True))


def get_service(request: Request) -> ModelService:
    service: ModelService | None = getattr(request.app.state, "service", None)
    if service is None:  # only reachable if a route runs outside the lifespan
        raise HTTPException(status_code=503, detail="model not loaded")
    return service


Service = Annotated[ModelService, Depends(get_service)]


def _out(prediction_id: str, p: Prediction) -> PredictionOut:
    return PredictionOut(
        prediction_id=prediction_id, label=p.label, p_fake=p.p_fake, truncated=p.truncated
    )


def _context(request: Request) -> dict[str, str | None]:
    tag = request.headers.get(TAG_HEADER)
    return {
        "request_id": getattr(request.state, "request_id", None),
        "tag": tag[:64] if tag else None,
    }


def _configure_logging() -> None:
    """Send our JSON lines to stderr at INFO; uvicorn only configures its own loggers."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


def create_app(settings: ServingSettings | None = None, loader: Loader | None = None) -> FastAPI:
    _configure_logging()
    settings = settings or ServingSettings.from_env()
    load = loader or default_loader
    metrics = ModelMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        start = time.perf_counter()
        predictor = load(settings)
        metrics.set_model(predictor.metadata.model_version, predictor.metadata.format)
        store = (
            PredictionStore(settings.prediction_db, log_raw_text=settings.log_raw_text)
            if settings.prediction_db
            else None
        )
        app.state.service = ModelService(predictor, settings, metrics, store)
        logger.info(
            json.dumps(
                {
                    "event": "model_loaded",
                    "source": settings.model_source,
                    "model_version": predictor.metadata.model_version,
                    "format": predictor.metadata.format,
                    "load_s": round(time.perf_counter() - start, 2),
                    "prediction_db": settings.prediction_db,
                    "log_raw_text": settings.log_raw_text,
                }
            )
        )
        yield
        app.state.service = None
        if store is not None:
            store.close()

    app = FastAPI(
        title="Fake news headline classifier",
        version="1.0.0",
        description=INTENDED_USE,
        lifespan=lifespan,
        responses={422: {"model": ErrorResponse}},
    )
    # HTTP request count and duration by route and status class, on the app's own registry.
    # The default per-route buckets (0.1, 0.5, 1 s) are too coarse: a 105 ms request would be
    # interpolated to a p95 of ~0.47 s. Use the same buckets as the model latency.
    Instrumentator(registry=metrics.registry, excluded_handlers=["/metrics"]).instrument(
        app, latency_lowr_buckets=LATENCY_BUCKETS
    ).expose(app, include_in_schema=False)

    @app.middleware("http")
    async def request_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """One JSON log line per request, and a request id the client can quote."""
        if request.url.path == "/metrics":  # scraped every few seconds; not worth a log line
            return await call_next(request)
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500  # if the route raises, the client gets a 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info(
                json.dumps(
                    {
                        "event": "request",
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status": status,
                        "ms": round(elapsed_ms, 1),
                    }
                )
            )
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def ui() -> FileResponse:
        """The single-page UI (see ``static/``)."""
        return FileResponse(STATIC_DIR / "index.html", headers=UI_HEADERS)

    @app.exception_handler(InvalidInputError)
    async def invalid_input(request: Request, exc: InvalidInputError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(request: Request) -> HealthResponse:
        """Liveness and readiness: ``model_loaded`` is true once the model can serve."""
        service: ModelService | None = getattr(request.app.state, "service", None)
        version = service.predictor.metadata.model_version if service else None
        return HealthResponse(status="ok", model_loaded=service is not None, model_version=version)

    @app.get("/metadata", response_model=MetadataResponse, tags=["ops"])
    def metadata(service: Service) -> MetadataResponse:
        """Which model is serving, how it was calibrated, and what it was evaluated on."""
        meta = service.predictor.metadata
        return MetadataResponse(
            **meta.model_dump(
                include={
                    "model_name",
                    "model_version",
                    "base_model",
                    "format",
                    "max_length",
                    "threshold",
                    "temperature",
                    "data_version",
                    "split_strategy",
                    "git_commit",
                    "metrics",
                }
            ),
            max_batch=service.settings.max_batch,
            max_chars=MAX_CHARS,
            feedback_enabled=service.store is not None,
            intended_use=INTENDED_USE,
        )

    @app.post("/predict", response_model=PredictResponse, tags=["predict"])
    def predict(body: PredictRequest, service: Service, request: Request) -> PredictResponse:
        """Classify one headline."""
        pid, p = service.predict([body.text], **_context(request))[0]
        return PredictResponse(
            **_out(pid, p).model_dump(), model_version=p.model_version, latency_ms=p.latency_ms
        )

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["predict"])
    def predict_batch(
        body: BatchPredictRequest, service: Service, request: Request
    ) -> BatchPredictResponse:
        """Classify up to ``max_batch`` headlines (see /metadata) in one call, in order."""
        limit = service.settings.max_batch
        if len(body.texts) > limit:
            raise HTTPException(
                status_code=422,
                detail=f"{len(body.texts)} texts sent; the limit is {limit} per request",
            )
        preds = service.predict(body.texts, **_context(request))
        first = preds[0][1]
        return BatchPredictResponse(
            predictions=[_out(pid, p) for pid, p in preds],
            model_version=first.model_version,
            latency_ms=first.latency_ms,
        )

    @app.post(
        "/feedback",
        response_model=FeedbackResponse,
        status_code=201,
        tags=["feedback"],
        responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    def feedback(body: FeedbackRequest, service: Service) -> FeedbackResponse:
        """Report the correct label for a served prediction (its ``prediction_id``)."""
        if service.store is None:
            raise HTTPException(
                status_code=503, detail="prediction log is off (set FAKENEWS_PREDICTION_DB)"
            )
        try:
            predicted = service.store.add_feedback(body.prediction_id, body.label)
        except UnknownPredictionError:
            raise HTTPException(
                status_code=404, detail=f"unknown prediction_id {body.prediction_id}"
            ) from None
        correct = predicted == body.label
        service.metrics.feedback.labels(correct=str(correct).lower()).inc()
        return FeedbackResponse(
            prediction_id=body.prediction_id,
            predicted=predicted,
            correct=correct,
        )

    return app
