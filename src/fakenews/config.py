"""Project configuration loaded from YAML and validated with Pydantic.

Every script reads paths, seeds and hyperparameters from a config file instead of
hard-coded constants. Unknown keys are rejected, so a typo such as ``test_szie``
fails loudly instead of being silently ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fakenews.utils import find_project_root


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_StrictModel):
    """Locations of data and outputs. Relative paths are resolved against the project root."""

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    reports_dir: Path = Path("reports")

    def resolve(self, root: Path | None = None) -> PathsConfig:
        """Return a copy with every relative path made absolute under ``root``."""
        base = root or find_project_root()
        return PathsConfig(
            **{name: p if p.is_absolute() else base / p for name, p in self.model_dump().items()}
        )


class DataConfig(_StrictModel):
    """How the raw data is read and split."""

    true_file: str = "True.csv"
    fake_file: str = "Fake.csv"
    # SHA-256 of the raw files; the build stops if the data on disk is different.
    expected_sha256: dict[str, str] = Field(default_factory=dict)
    # Only titles: article bodies leak the label via the (Reuters) byline.
    text_column: Literal["title"] = "title"
    dedupe: bool = True
    val_size: float = Field(default=0.15, gt=0, lt=0.5)
    test_size: float = Field(default=0.15, gt=0, lt=0.5)
    split_strategies: tuple[Literal["random", "temporal"], ...] = ("random", "temporal")
    # True and fake articles cover different date ranges; use only the shared window so the
    # temporal split doesn't let "older" mean "fake".
    temporal_overlap_only: bool = True
    ood_sources: tuple[Literal["politifact", "gossipcop"], ...] = ("politifact", "gossipcop")
    ood_subdir: str = "fakenewsnet"

    @model_validator(mode="after")
    def _check_split_sizes(self) -> Self:
        if self.val_size + self.test_size >= 0.5:
            raise ValueError("val_size + test_size must leave at least half the data for training")
        return self


class TrackingConfig(_StrictModel):
    """Where MLflow stores runs (SQLite) and artifacts (files).

    Relative paths are resolved against the project root.
    """

    db_path: Path = Path("mlruns/mlflow.db")
    artifact_root: Path = Path("mlruns/artifacts")
    registered_model: str = "fakenews-classifier"

    def tracking_uri(self, root: Path | None = None) -> str:
        """SQLAlchemy URI for the SQLite backend, always absolute so the cwd doesn't matter."""
        base = root or find_project_root()
        db = self.db_path if self.db_path.is_absolute() else base / self.db_path
        return f"sqlite:///{db.as_posix()}"

    def artifact_dir(self, root: Path | None = None) -> Path:
        base = root or find_project_root()
        return self.artifact_root if self.artifact_root.is_absolute() else base / self.artifact_root


class EvalConfig(_StrictModel):
    """How every model is scored. Shared by baselines and fine-tuned models."""

    # Macro F1, not accuracy: the temporal test set is only ~11% fake.
    primary_metric: Literal["macro_f1"] = "macro_f1"
    threshold: float = Field(default=0.5, gt=0, lt=1)
    bootstrap_samples: int = Field(default=1000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1)
    calibration_bins: int = Field(default=15, ge=5)
    error_examples: int = Field(default=50, ge=0)


class ProjectConfig(_StrictModel):
    """Top-level configuration."""

    seed: int = 42
    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    tracking: TrackingConfig = TrackingConfig()
    eval: EvalConfig = EvalConfig()


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML config file. An empty file gives the defaults."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level, got {type(raw).__name__}")
    return ProjectConfig.model_validate(raw)
