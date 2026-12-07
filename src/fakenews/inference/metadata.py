"""model_metadata.json: everything needed to load, trust and trace one released model.

It travels with the weights (in the registered model version's artifact folder), so whoever
loads ``models:/fakenews-classifier@champion`` gets the temperature, threshold, label map,
data version and evaluation results that belong to exactly those weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FILENAME = "model_metadata.json"


class ModelMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    model_name: str  # registered model name
    model_version: str | None = None  # registry version; None for an unregistered local model
    run_id: str | None = None  # MLflow training run
    base_model: str
    base_revision: str | None = None
    format: Literal["adapter", "merged"] = "adapter"  # LoRA adapter on a base, or merged weights
    quantize_4bit: bool = True  # how the base is loaded (adapter format only)
    # merged format: LoRA was folded into the *dequantized NF4* base (the weights it was
    # trained against) rather than the original 16-bit base.
    merged_from_nf4: bool | None = None
    max_length: int = Field(ge=8)
    label_map: dict[int, str] = Field(default_factory=lambda: {0: "true", 1: "fake"})
    threshold: float = Field(default=0.5, gt=0, lt=1)
    temperature: float = Field(default=1.0, gt=0)
    temperature_fit_on: str | None = None
    data_version: str
    split_strategy: str
    git_commit: str | None = None
    metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    created_at: str

    def write(self, directory: Path) -> Path:
        path = directory / FILENAME
        path.write_text(self.model_dump_json(indent=2) + chr(10), encoding="utf-8", newline=chr(10))
        return path

    @classmethod
    def read(cls, directory: Path) -> ModelMetadata:
        path = directory / FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Package the model first: uv run poe release package"
            )
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))
