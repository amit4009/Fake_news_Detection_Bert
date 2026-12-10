"""Release helpers that don't need a model: the calibration report and promotion guard."""

from pathlib import Path

import mlflow
import numpy as np
import pytest

from fakenews.config import ProjectConfig, TrackingConfig
from fakenews.evaluation.calibration import sigmoid
from fakenews.inference.release import calibration_report, promote_version
from fakenews.tracking import configure
from fakenews.training.registry import CHAMPION, register_adapter, version_for_alias


def test_calibration_report_keeps_f1_and_improves_overconfident_scores() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 5000)
    y = (rng.random(5000) < sigmoid(z)).astype(np.int64)
    report = calibration_report({"val": (y, z * 4)}, temperature=4.0)["val"]
    assert report["ece_after"] < report["ece_before"]
    assert report["nll_after"] < report["nll_before"]
    assert 0 < report["macro_f1"] <= 1


def test_promote_requires_packaged_version(tmp_path: Path) -> None:
    tracking = TrackingConfig(
        db_path=tmp_path / "m.db", artifact_root=tmp_path / "art", registered_model="m"
    )
    configure(tracking, tmp_path)
    config = ProjectConfig(tracking=tracking)
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_config.json").write_text("{}")
    with mlflow.start_run() as run:
        mlflow.log_artifacts(str(tmp_path / "adapter"), "adapter")

    unpackaged = register_adapter("m", run.info.run_id)
    with pytest.raises(RuntimeError, match="package"):
        promote_version(config, unpackaged, CHAMPION)
    assert version_for_alias("m", CHAMPION) is None

    packaged = register_adapter("m", run.info.run_id, tags={"packaged": "true"})
    promote_version(config, packaged, CHAMPION)
    assert version_for_alias("m", CHAMPION) == packaged
