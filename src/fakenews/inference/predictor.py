"""The one prediction path shared by the API, batch scripts and tests.

``Predictor`` owns everything around the model: input normalization (identical to training),
validation, truncation flags, temperature scaling, the decision threshold and timing. The model
itself sits behind the small ``Scorer`` protocol, so this module needs no torch and is fully
tested in CI with a fake scorer.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from fakenews.data.clean import clean_title
from fakenews.evaluation.calibration import sigmoid
from fakenews.evaluation.protocol import FloatArray
from fakenews.inference.metadata import ModelMetadata

MAX_CHARS = 1000  # a headline; longer inputs are rejected, not silently cut


class InvalidInputError(ValueError):
    """Raised for inputs the model must not score (empty after cleaning, or far too long)."""


@runtime_checkable
class Scorer(Protocol):
    """Anything that turns cleaned titles into log-odds of "fake"."""

    def logits(self, texts: Sequence[str]) -> FloatArray: ...

    def token_counts(self, texts: Sequence[str]) -> list[int]: ...


@dataclass(frozen=True)
class Prediction:
    label: str  # "fake" or "true"
    p_fake: float  # calibrated probability
    truncated: bool  # the title was longer than max_length tokens; only its start was read
    model_version: str | None
    latency_ms: float  # time to score the whole request this prediction came from

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Predictor:
    def __init__(self, scorer: Scorer, metadata: ModelMetadata) -> None:
        self.scorer = scorer
        self.metadata = metadata

    def prepare(self, texts: Sequence[str]) -> list[str]:
        """Apply training's normalization (NFKC + whitespace) and reject unusable inputs."""
        cleaned = [clean_title(t) for t in texts]
        empty = [i for i, t in enumerate(cleaned) if not t]
        if empty:
            raise InvalidInputError(f"empty text at position(s) {empty}")
        too_long = [i for i, t in enumerate(cleaned) if len(t) > MAX_CHARS]
        if too_long:
            raise InvalidInputError(
                f"text longer than {MAX_CHARS} characters at position(s) {too_long}; "
                "this model classifies headlines"
            )
        return cleaned

    def p_fake(self, texts: Sequence[str]) -> FloatArray:
        """Calibrated P(fake) for already-cleaned texts (used for evaluation parity checks)."""
        return sigmoid(self.scorer.logits(texts) / self.metadata.temperature)

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        if not texts:
            return []
        start = time.perf_counter()
        cleaned = self.prepare(texts)
        probs = self.p_fake(cleaned)
        truncated = np.asarray(self.scorer.token_counts(cleaned)) > self.metadata.max_length
        latency_ms = (time.perf_counter() - start) * 1000
        meta = self.metadata
        return [
            Prediction(
                label=meta.label_map[int(p >= meta.threshold)],
                p_fake=float(p),
                truncated=bool(cut),
                model_version=meta.model_version,
                latency_ms=latency_ms,
            )
            for p, cut in zip(probs, truncated, strict=True)
        ]

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]
