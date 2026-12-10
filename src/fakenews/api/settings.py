"""Serving settings, read from environment variables so a container can change them.

=========================  =======================================  ================================
Variable                   Default                                  Meaning
=========================  =======================================  ================================
FAKENEWS_MODEL_SOURCE      models:/fakenews-classifier@champion     registry URI or release folder
FAKENEWS_DEVICE            auto                                     auto, cpu or cuda
FAKENEWS_TORCH_THREADS     (torch default)                          CPU threads for inference
FAKENEWS_MAX_BATCH         16                                       titles per /predict/batch call
FAKENEWS_PREDICTION_DB     (off)                                    SQLite prediction/feedback log
FAKENEWS_LOG_RAW_TEXT      false                                    store titles, not only hashes
=========================  =======================================  ================================

The CPU deployment serves the merged weights folder (``outputs/merged/v3``, see
docs/decisions/003-serve-0.5b-on-fargate.md); a GPU machine can load ``@champion`` (4-bit adapter)
directly.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PREFIX = "FAKENEWS_"


class ServingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_source: str = "models:/fakenews-classifier@champion"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    torch_threads: int | None = Field(default=None, ge=1)
    # CPU scores ~3 titles/s on 2 threads (reports/benchmark.md), so 16 titles is ~5 s.
    max_batch: int = Field(default=16, ge=1, le=256)
    # Prediction log (Phase 8). Off unless a path is set; raw titles only when opted in.
    prediction_db: str | None = None
    log_raw_text: bool = False

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ServingSettings:
        env = os.environ if environ is None else environ
        values = {
            name: env[PREFIX + name.upper()]
            for name in cls.model_fields
            if env.get(PREFIX + name.upper(), "") != ""
        }
        return cls.model_validate(values)
