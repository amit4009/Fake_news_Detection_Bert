from pathlib import Path

import mlflow
import pytest

from fakenews.config import ProjectConfig, TrackingConfig
from fakenews.tracking import environment_info, flatten, git_info, start_run


@pytest.fixture
def config(tmp_path: Path) -> ProjectConfig:
    """A config whose MLflow store lives in a temporary folder."""
    return ProjectConfig(
        tracking=TrackingConfig(
            db_path=tmp_path / "mlflow.db", artifact_root=tmp_path / "artifacts"
        )
    )


def test_flatten_nested_mapping() -> None:
    assert flatten({"a": 1, "b": {"c": True, "d": {"e": "x"}}}) == {
        "a": "1",
        "b.c": "True",
        "b.d.e": "x",
    }


def test_flatten_truncates_long_values() -> None:
    assert len(flatten({"long": "x" * 2000})["long"]) == 500


def test_git_info_outside_repo_is_unknown(tmp_path: Path) -> None:
    assert git_info(tmp_path)["git.commit"] == "unknown"


def test_environment_info_has_python_and_mlflow() -> None:
    info = environment_info()
    assert "python" in info
    assert "pkg.mlflow" in info


def test_tracking_uri_is_absolute(tmp_path: Path) -> None:
    uri = TrackingConfig().tracking_uri(tmp_path)
    assert uri == f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"


def test_start_run_logs_config_params_and_tags(config: ProjectConfig, tmp_path: Path) -> None:
    with start_run(
        "unit-test",
        config,
        run_name="demo",
        params={"lr": 2e-4, "lora": {"r": 16}},
        tags={"phase": "2"},
        root=tmp_path,
    ) as run:
        mlflow.log_metric("accuracy", 0.9)
        run_id = run.info.run_id

    logged = mlflow.get_run(run_id)
    assert logged.data.params["seed"] == "42"
    assert logged.data.params["data.text_column"] == "title"
    assert logged.data.params["run.lr"] == "0.0002"
    assert logged.data.params["run.lora.r"] == "16"
    assert logged.data.tags["phase"] == "2"
    assert "git.commit" in logged.data.tags
    assert logged.data.metrics["accuracy"] == pytest.approx(0.9)
    assert logged.info.run_name == "demo"


def test_experiment_artifacts_go_under_artifact_root(config: ProjectConfig, tmp_path: Path) -> None:
    with start_run("artifacts-test", config, root=tmp_path) as run:
        mlflow.log_dict({"hello": "world"}, "check.json")
    experiment = mlflow.get_experiment(run.info.experiment_id)
    assert experiment.name == "artifacts-test"
    assert (tmp_path / "artifacts" / "artifacts-test").is_dir()
    assert any((tmp_path / "artifacts").rglob("check.json"))
