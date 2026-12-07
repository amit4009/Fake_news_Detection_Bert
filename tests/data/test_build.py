"""End-to-end: build all datasets from the synthetic raw files and log them to MLflow."""

import json
from pathlib import Path

import mlflow
import pandas as pd

from fakenews.config import DataConfig, PathsConfig, ProjectConfig, TrackingConfig
from fakenews.data.build import build, log_to_mlflow
from fakenews.data.validate import content_hash
from fakenews.tracking import start_run


def make_config(tmp_path: Path) -> ProjectConfig:
    return ProjectConfig(
        paths=PathsConfig(
            raw_dir=tmp_path / "data" / "raw",
            processed_dir=tmp_path / "data" / "processed",
            reports_dir=tmp_path / "reports",
        ),
        data=DataConfig(ood_sources=("politifact",)),
        tracking=TrackingConfig(
            db_path=tmp_path / "mlruns" / "mlflow.db", artifact_root=tmp_path / "mlruns" / "art"
        ),
    )


def test_build_writes_validated_splits_card_and_manifest(raw_dir: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manifest, _ = build(config, tmp_path, download=False)

    processed = tmp_path / "data" / "processed"
    for strategy in ("random", "temporal"):
        for name in ("train", "val", "test", "test_neutral"):
            df = pd.read_parquet(processed / strategy / f"{name}.parquet")
            assert set(df.columns) == {"title", "label", "key", "date"}  # no subject or body
            assert content_hash(df) == manifest["files"][f"{strategy}/{name}"]["sha256"]
    neutral = pd.read_parquet(processed / "random" / "test_neutral.parquet")
    assert not neutral["title"].str.contains(r"\[video\]|watch:", case=False).any()

    assert manifest["dedupe"]["rows_after"] == 120
    assert manifest["ood"]["politifact"]["rows_after"] == 5
    assert (
        json.loads((processed / "manifest.json").read_text())["data_version"]
        == manifest["data_version"]
    )
    card = (tmp_path / "reports" / "data_card.md").read_text()
    assert "# Data Card" in card and manifest["data_version"] in card


def test_build_is_deterministic(raw_dir: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    first, _ = build(config, tmp_path, download=False)
    second, _ = build(config, tmp_path, download=False)
    assert first["data_version"] == second["data_version"]


def test_build_logs_to_mlflow(raw_dir: Path, tmp_path: Path) -> None:
    config = make_config(tmp_path)
    with start_run("data", config, run_name="build", root=tmp_path) as run:
        manifest, probes = build(config, tmp_path, download=False)
        log_to_mlflow(manifest, probes, tmp_path)

    logged = mlflow.get_run(run.info.run_id)
    assert logged.data.tags["data_version"] == manifest["data_version"]
    assert logged.data.metrics["random.train.rows"] == manifest["files"]["random/train"]["rows"]
    artifacts = {a.path for a in mlflow.artifacts.list_artifacts(run_id=run.info.run_id)}
    assert {"manifest.json", "data_card.md", "style_cue_rates.csv"} <= artifacts
