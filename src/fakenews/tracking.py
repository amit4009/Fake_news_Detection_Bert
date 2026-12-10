"""MLflow experiment tracking helpers.

Every data build, baseline, training run and drift report goes through ``start_run``, so each
MLflow run records the same lineage: flattened config, git commit, dirty-tree flag, seed and
key package versions. Runs are stored in a local SQLite database (``mlruns/mlflow.db``) and can
be browsed with ``uv run poe mlflow``.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Silence MLflow's start-up hint about its bundled assistant skills; it is not relevant here.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from pydantic import BaseModel

from fakenews.config import ProjectConfig, TrackingConfig
from fakenews.utils import find_project_root

PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "scikit-learn", "mlflow")
MAX_PARAM_LENGTH = 500  # MLflow param values are strings; keep them readable in the UI


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested mappings to dotted keys with string values, e.g. {"data.val_size": "0.15"}."""
    flat: dict[str, str] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = str(value)[:MAX_PARAM_LENGTH]
    return flat


def git_info(root: Path | None = None) -> dict[str, str]:
    """Current commit and whether the working tree has uncommitted changes."""
    cwd = root or find_project_root()

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "git.commit": run("rev-parse", "HEAD"),
            "git.branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "git.dirty": str(bool(run("status", "--porcelain"))).lower(),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git.commit": "unknown", "git.branch": "unknown", "git.dirty": "unknown"}


def environment_info() -> dict[str, str]:
    """Python version and installed versions of the packages that affect results."""
    info = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            info[f"pkg.{package}"] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return info


def configure(tracking: TrackingConfig, root: Path | None = None) -> str:
    """Point MLflow at the project's SQLite store. Returns the tracking URI."""
    uri = tracking.tracking_uri(root)
    Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    return uri


def get_or_create_experiment(name: str, tracking: TrackingConfig, root: Path | None = None) -> str:
    """Return the experiment ID, creating it with artifacts under ``artifact_root/<name>``."""
    existing = mlflow.get_experiment_by_name(name)
    if existing is not None:
        return str(existing.experiment_id)
    artifact_dir = tracking.artifact_dir(root) / name
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return str(mlflow.create_experiment(name, artifact_location=artifact_dir.as_uri()))


@contextmanager
def start_run(
    experiment: str,
    config: ProjectConfig,
    *,
    run_name: str | None = None,
    params: BaseModel | Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    system_metrics: bool = False,
    root: Path | None = None,
) -> Generator[mlflow.ActiveRun, None, None]:
    """Start an MLflow run that always logs config, extra params, git and environment info.

    Args:
        experiment: experiment name, e.g. "data", "baselines", "qlora", "drift".
        config: the project config; logged as flattened params.
        run_name: display name in the MLflow UI.
        params: run-specific settings (e.g. a model's hyperparameters), logged with a "run." prefix.
        tags: extra tags such as {"phase": "2"}.
        system_metrics: log CPU/GPU utilization and memory while the run is active.
        root: project root (defaults to the folder containing pyproject.toml).
    """
    configure(config.tracking, root)
    experiment_id = get_or_create_experiment(experiment, config.tracking, root)
    with mlflow.start_run(
        experiment_id=experiment_id, run_name=run_name, log_system_metrics=system_metrics
    ) as run:
        mlflow.log_params(flatten(config.model_dump(mode="json")))
        if params is not None:
            raw = params.model_dump(mode="json") if isinstance(params, BaseModel) else params
            mlflow.log_params(flatten(raw, prefix="run."))
        mlflow.set_tags({**git_info(root), **environment_info(), **(tags or {})})
        yield run
