"""MLflow model registry: register trained adapters and move the champion/challenger aliases.

MLflow 3's ``register_model`` only accepts MLflow-format models, so adapters are registered
with the lower-level ``create_model_version`` pointing at the run's ``adapter`` artifact folder.
Serving loads ``models:/<name>@champion``; promotion and rollback are alias moves.
"""

from __future__ import annotations

from collections.abc import Mapping

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

CHALLENGER, CHAMPION = "challenger", "champion"


def register_adapter(
    name: str,
    run_id: str,
    artifact_path: str = "adapter",
    tags: Mapping[str, str] | None = None,
    alias: str | None = CHALLENGER,
) -> str:
    """Create a new model version from a run's adapter artifacts. Returns the version number."""
    client = MlflowClient()
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(
            name, description="QLoRA adapters for fake-news headline classification"
        )
    version = client.create_model_version(
        name, source=f"runs:/{run_id}/{artifact_path}", run_id=run_id, tags=dict(tags or {})
    )
    if alias:
        client.set_registered_model_alias(name, alias, version.version)
    return str(version.version)


def promote(name: str, version: str, alias: str = CHAMPION) -> None:
    """Point an alias (default: champion) at a version. Rollback = promote the old version."""
    MlflowClient().set_registered_model_alias(name, alias, version)


def version_for_alias(name: str, alias: str) -> str | None:
    try:
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None
