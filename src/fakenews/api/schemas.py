"""Request and response bodies. FastAPI validates against these and publishes them in /docs."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from fakenews.inference.predictor import MAX_CHARS

# Raw input may carry extra whitespace that cleaning removes, so the schema allows some slack;
# the Predictor enforces the exact MAX_CHARS limit after cleaning. This bound only stops
# oversized payloads before they reach the model.
RAW_MAX_CHARS = 2 * MAX_CHARS

INTENDED_USE = (
    "Scores how much an English news headline resembles the fake-news headlines of the ISOT "
    "dataset (US politics and world news, 2016-2017). It is not a fact checker: it does not "
    "verify claims, and it is unreliable on other sources and topics (out-of-domain macro F1 "
    "is about 0.59 on PolitiFact and 0.30 on GossipCop)."
)

Title = Annotated[str, Field(min_length=1, max_length=RAW_MAX_CHARS)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictRequest(_Strict):
    text: Title = Field(
        examples=["Senate passes bipartisan infrastructure bill after weeks of talks"]
    )


class BatchPredictRequest(_Strict):
    # The upper limit comes from ServingSettings.max_batch and is checked in the route, so it
    # can change per deployment without changing the schema.
    texts: list[Title] = Field(
        min_length=1,
        examples=[["Senate passes infrastructure bill", "Pope endorses candidate, sources say"]],
    )


class PredictionOut(BaseModel):
    prediction_id: str = Field(description="Quote this id in POST /feedback")
    label: Literal["fake", "true"]
    p_fake: float = Field(ge=0, le=1, description="Calibrated probability that the title is fake")
    truncated: bool = Field(description="Title was longer than the model reads; only its start")


class PredictResponse(PredictionOut):
    model_version: str | None
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictionOut]
    model_version: str | None
    latency_ms: float


class FeedbackRequest(_Strict):
    prediction_id: str = Field(min_length=1, max_length=64)
    label: Literal["fake", "true"] = Field(description="The correct label for that headline")


class FeedbackResponse(BaseModel):
    prediction_id: str
    predicted: Literal["fake", "true"]
    correct: bool


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str | None


class MetadataResponse(BaseModel):
    model_name: str
    model_version: str | None
    base_model: str
    format: str
    max_length: int
    threshold: float
    temperature: float
    data_version: str
    split_strategy: str
    git_commit: str | None
    metrics: dict[str, dict[str, float]]
    max_batch: int
    max_chars: int
    feedback_enabled: bool = Field(description="POST /feedback is available (prediction log on)")
    intended_use: str


class ErrorResponse(BaseModel):
    detail: str
