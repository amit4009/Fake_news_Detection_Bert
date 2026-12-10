"""Project configuration loaded from YAML and validated with Pydantic.

Every script reads paths, seeds and hyperparameters from a config file instead of
hard-coded constants. Unknown keys are rejected, so a typo such as ``test_szie``
fails loudly instead of being silently ignored.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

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


class LoraSettings(_StrictModel):
    """LoRA adapter shape. Update = (alpha / r) * B @ A on each target projection."""

    r: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0, lt=1)
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


class QLoRAConfig(_StrictModel):
    """QLoRA fine-tuning of a decoder LLM as a 2-class sequence classifier."""

    base_model: str = "Qwen/Qwen2.5-1.5B"
    revision: str | None = None  # pin a Hub commit for reproducibility
    quantize_4bit: bool = True  # NF4 + double quantization; False = 16-bit base (tests, CPU)
    split_strategy: Literal["random", "temporal"] = "random"
    max_length: int = Field(default=64, ge=8)  # Qwen tokens; covers >99.9% of titles
    batch_size: int = Field(default=16, ge=1)
    eval_batch_size: int = Field(default=64, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    epochs: float = Field(default=2.0, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    warmup_ratio: float = Field(default=0.03, ge=0, lt=1)
    max_grad_norm: float = Field(default=1.0, gt=0)
    eval_every_steps: int = Field(default=400, ge=1)
    early_stopping_patience: int = Field(default=3, ge=1)  # evaluations without improvement
    # Share of training titles replaced by their style-neutralized form each epoch, so the
    # model can't rely on capitals, tags and curly quotes. 0 = off.
    style_augment_prob: float = Field(default=0.0, ge=0, le=1)
    # Which validation set picks the best checkpoint. Raw validation titles still carry the
    # style shortcuts, so selecting on them rewards shortcut learning (pilot: val F1 1.00,
    # style-neutral test 0.60). Selecting on the style-neutral version matches the goal.
    select_on: Literal["raw", "style_neutral"] = "style_neutral"
    max_train_samples: int | None = Field(default=None, ge=10)  # pilot runs
    gradient_checkpointing: bool = True
    lora: LoraSettings = LoraSettings()


class DriftThresholds(_StrictModel):
    """When a drift check counts as drifted. See docs/decisions/004-monitoring.md."""

    # Population stability index: < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant shift.
    psi: float = Field(default=0.2, gt=0)
    # Share of predictions labelled "fake", in absolute points (0.15 = 15 points).
    fake_share_delta: float = Field(default=0.15, gt=0, lt=1)
    # ROC-AUC of a classifier telling current titles from reference titles (0.5 = same).
    domain_auc: float = Field(default=0.75, gt=0.5, lt=1)
    # Rise in the share of words never seen in the reference window.
    oov_rate_delta: float = Field(default=0.10, gt=0, lt=1)


class MonitoringConfig(_StrictModel):
    """Drift report settings (scripts/drift_report.py)."""

    thresholds: DriftThresholds = DriftThresholds()
    psi_bins: int = Field(default=10, ge=4)
    min_window: int = Field(default=200, ge=20)  # fewer predictions than this: no verdict
    domain_cv_folds: int = Field(default=5, ge=2)


class ProjectConfig(_StrictModel):
    """Top-level configuration."""

    seed: int = 42
    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    tracking: TrackingConfig = TrackingConfig()
    eval: EvalConfig = EvalConfig()
    qlora: QLoRAConfig = QLoRAConfig()
    monitoring: MonitoringConfig = MonitoringConfig()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping, resolving ``extends: <file>`` (relative to this file) recursively."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level, got {type(raw).__name__}")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(_read_yaml(path.parent / str(parent)), raw)


def parse_overrides(items: Sequence[str]) -> dict[str, Any]:
    """Turn ["qlora.epochs=1", "seed=7"] into a nested dict; values are parsed as YAML."""
    result: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        node = result
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return result


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> ProjectConfig:
    """Load and validate a YAML config file, then apply ``key=value`` overrides.

    An empty file gives the defaults. ``extends: base.yaml`` inherits from another file.
    """
    raw = _deep_merge(_read_yaml(Path(path)), parse_overrides(overrides))
    return ProjectConfig.model_validate(raw)
