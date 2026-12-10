"""The one interface every model implements, from a regex to the QLoRA LLM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@runtime_checkable
class Classifier(Protocol):
    """A fake-news classifier.

    ``predict_proba`` returns P(fake) for each title, shape (n,). Thresholding, metrics,
    calibration and logging all happen in the evaluation harness, so adding a model only
    means implementing these three members.
    """

    name: str

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> Self: ...

    def predict_proba(self, texts: Sequence[str]) -> FloatArray: ...

    def params(self) -> dict[str, Any]: ...
