"""Model registry: versions, champion/challenger aliases and promotion, on a temp store."""

from pathlib import Path

import mlflow

from fakenews.config import TrackingConfig
from fakenews.tracking import configure
from fakenews.training.registry import (
    CHALLENGER,
    CHAMPION,
    promote,
    register_adapter,
    version_for_alias,
)


def run_with_adapter(tmp_path: Path, content: str) -> str:
    adapter = tmp_path / f"adapter-{content}"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(content)
    with mlflow.start_run() as run:
        mlflow.log_artifacts(str(adapter), "adapter")
    return str(run.info.run_id)


def test_register_promote_and_rollback(tmp_path: Path) -> None:
    configure(TrackingConfig(db_path=tmp_path / "m.db", artifact_root=tmp_path / "art"), tmp_path)
    name = "test-model"

    v1 = register_adapter(name, run_with_adapter(tmp_path, "one"), tags={"base_model": "x"})
    assert v1 == "1"
    assert version_for_alias(name, CHALLENGER) == "1"
    assert version_for_alias(name, CHAMPION) is None

    promote(name, v1)
    v2 = register_adapter(name, run_with_adapter(tmp_path, "two"))
    assert version_for_alias(name, CHALLENGER) == "2"
    assert version_for_alias(name, CHAMPION) == "1"

    promote(name, v2)
    downloaded = Path(mlflow.artifacts.download_artifacts(f"models:/{name}@{CHAMPION}"))
    assert (downloaded / "adapter_config.json").read_text() == "two"

    promote(name, v1)  # rollback is just moving the alias back
    assert version_for_alias(name, CHAMPION) == "1"


def test_register_without_alias(tmp_path: Path) -> None:
    configure(TrackingConfig(db_path=tmp_path / "m.db", artifact_root=tmp_path / "art"), tmp_path)
    register_adapter("m", run_with_adapter(tmp_path, "x"), alias=None)
    assert version_for_alias("m", CHALLENGER) is None
