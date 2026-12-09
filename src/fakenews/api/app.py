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
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from fakenews.api.schemas import (
    INTENDED_USE,
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    HealthResponse,
    MetadataResponse,
    PredictionOut,
    PredictRequest,
    PredictResponse,
)
from fakenews.api.settings import ServingSettings
from fakenews.inference.predictor import MAX_CHARS, InvalidInputError, Prediction, Predictor

logger = logging.getLogger("fakenews.api")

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
    """The loaded predictor plus the lock that serializes access to it."""

    def __init__(self, predictor: Predictor, settings: ServingSettings) -> None:
        self.predictor = predictor
        self.settings = settings
        self._lock = threading.Lock()

    def predict(self, texts: list[str]) -> list[Prediction]:
        with self._lock:
            return self.predictor.predict(texts)


def get_service(request: Request) -> ModelService:
    service: ModelService | None = getattr(request.app.state, "service", None)
    if service is None:  # only reachable if a route runs outside the lifespan
        raise HTTPException(status_code=503, detail="model not loaded")
    return service


Service = Annotated[ModelService, Depends(get_service)]


def _out(p: Prediction) -> PredictionOut:
    return PredictionOut(label=p.label, p_fake=p.p_fake, truncated=p.truncated)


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

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        start = time.perf_counter()
        predictor = load(settings)
        app.state.service = ModelService(predictor, settings)
        logger.info(
            json.dumps(
                {
                    "event": "model_loaded",
                    "source": settings.model_source,
                    "model_version": predictor.metadata.model_version,
                    "format": predictor.metadata.format,
                    "load_s": round(time.perf_counter() - start, 2),
                }
            )
        )
        yield
        app.state.service = None

    app = FastAPI(
        title="Fake news headline classifier",
        version="1.0.0",
        description=INTENDED_USE,
        lifespan=lifespan,
        responses={422: {"model": ErrorResponse}},
    )

    @app.middleware("http")
    async def request_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """One JSON log line per request, and a request id the client can quote."""
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        logger.info(
            json.dumps(
                {
                    "event": "request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round(elapsed_ms, 1),
                }
            )
        )
        return response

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
            intended_use=INTENDED_USE,
        )

    @app.post("/predict", response_model=PredictResponse, tags=["predict"])
    def predict(body: PredictRequest, service: Service) -> PredictResponse:
        """Classify one headline."""
        p = service.predict([body.text])[0]
        return PredictResponse(
            **_out(p).model_dump(), model_version=p.model_version, latency_ms=p.latency_ms
        )

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["predict"])
    def predict_batch(body: BatchPredictRequest, service: Service) -> BatchPredictResponse:
        """Classify up to ``max_batch`` headlines (see /metadata) in one call, in order."""
        limit = service.settings.max_batch
        if len(body.texts) > limit:
            raise HTTPException(
                status_code=422,
                detail=f"{len(body.texts)} texts sent; the limit is {limit} per request",
            )
        preds = service.predict(body.texts)
        return BatchPredictResponse(
            predictions=[_out(p) for p in preds],
            model_version=preds[0].model_version,
            latency_ms=preds[0].latency_ms,
        )

    return app
