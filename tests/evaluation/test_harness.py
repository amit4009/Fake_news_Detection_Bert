"""Harness, error analysis, dataset loading and leaderboard, end to end on tiny data."""

import json
from pathlib import Path
from typing import Any, Self

import mlflow
import numpy as np
import pandas as pd
import pytest

from fakenews.baselines.models import RegexCapsClassifier
from fakenews.config import EvalConfig, ProjectConfig, TrackingConfig
from fakenews.data.validate import content_hash
from fakenews.evaluation.datasets import EvalData, load_eval_data
from fakenews.evaluation.errors import confident_errors
from fakenews.evaluation.harness import evaluate, train_evaluate_log
from fakenews.evaluation.leaderboard import fetch_runs, render_leaderboard
from fakenews.evaluation.protocol import FloatArray

FAST = EvalConfig(bootstrap_samples=100, error_examples=3)


def frame(titles: list[str], labels: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"title": titles, "label": labels, "key": [t.lower() for t in titles]})


def tiny_data() -> EvalData:
    train = frame(["calm news", "SHOCKING story", "quiet day", "HUGE scandal"], [0, 1, 0, 1])
    test = frame(["a calm update", "HUGE lie told", "TOTAL hoax", "the vote"], [0, 1, 1, 0])
    neutral = test.assign(title=test["title"].str.lower())
    ood = frame(["Mayor opens park", "aliens built pyramids"], [0, 1])
    return EvalData(
        strategy="random",
        data_version="v-test",
        train=train,
        val=train,
        tests={"test": test, "test_neutral": neutral, "ood_politifact": ood},
    )


def test_evaluate_scores_every_test_set_and_robustness() -> None:
    report = evaluate(RegexCapsClassifier(), tiny_data(), FAST)
    assert set(report.metrics) == {"test", "test_neutral", "ood_politifact", "robustness"}
    assert report.metrics["test"]["macro_f1"] == pytest.approx(1.0)
    assert report.metrics["test_neutral"]["recall_fake"] == 0.0  # no capitals left
    assert report.metrics["robustness"]["style_drop_macro_f1"] > 0.5
    assert "test.macro_f1_ci_low" in report.flat_metrics()


class BadShape:
    name = "bad"

    def fit(self, texts: Any, labels: Any) -> Self:
        return self

    def predict_proba(self, texts: Any) -> FloatArray:
        return np.zeros((len(texts), 2))

    def params(self) -> dict[str, Any]:
        return {}


def test_evaluate_rejects_wrong_probability_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        evaluate(BadShape(), tiny_data(), FAST)


def test_confident_errors_sorted_by_confidence() -> None:
    df = frame(["a", "b", "c", "d"], [0, 0, 1, 1])
    errors = confident_errors(df, np.array([0.9, 0.6, 0.05, 0.8]), k=5)
    assert errors["title"].tolist() == ["c", "a", "b"]  # confidences 0.95, 0.9, 0.6
    assert (errors["label"] != errors["predicted"]).all()


def test_train_evaluate_log_creates_leaderboard_run(tmp_path: Path) -> None:
    config = ProjectConfig(
        eval=FAST,
        tracking=TrackingConfig(db_path=tmp_path / "m.db", artifact_root=tmp_path / "art"),
    )
    train_evaluate_log(RegexCapsClassifier(), tiny_data(), config, root=tmp_path)

    runs = fetch_runs(["baselines"], "v-test")
    assert len(runs) == 1
    run = runs.iloc[0]
    assert run["tags.model"] == "regex_caps" and run["tags.leaderboard"] == "true"
    assert run["metrics.test.macro_f1"] == pytest.approx(1.0)
    artifacts = {a.path for a in mlflow.artifacts.list_artifacts(run_id=run["run_id"])}
    assert {"metrics.json", "errors.csv", "figures"} <= artifacts

    board = render_leaderboard(runs, "v-test")
    assert "`regex_caps`" in board and "## Random split" in board
    assert fetch_runs(["baselines"], "other-version").empty


def test_render_leaderboard_without_runs() -> None:
    assert "_No runs yet._" in render_leaderboard(pd.DataFrame(), "v")


def test_load_eval_data_detects_changed_files(tmp_path: Path) -> None:
    files = {
        "random/train": frame(["a b", "c d"], [0, 1]),
        "random/val": frame(["e f", "g h"], [0, 1]),
        "random/test": frame(["i j", "k l"], [0, 1]),
        "random/test_neutral": frame(["i j", "k l"], [0, 1]),
        "ood/politifact": frame(["m n", "o p"], [0, 1]),
    }
    manifest = {"data_version": "v1", "files": {}}
    for name, df in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(tmp_path / f"{name}.parquet")
        manifest["files"][name] = {"sha256": content_hash(df)}  # type: ignore[index]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    data = load_eval_data(tmp_path, "random")
    assert set(data.tests) == {"test", "test_neutral", "ood_politifact"}
    assert data.data_version == "v1"

    files["random/test"].assign(label=[1, 0]).to_parquet(tmp_path / "random" / "test.parquet")
    with pytest.raises(ValueError, match="does not match manifest"):
        load_eval_data(tmp_path, "random")
