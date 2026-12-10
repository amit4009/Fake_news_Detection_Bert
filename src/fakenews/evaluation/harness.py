"""The evaluation harness: every model is trained and scored the same way and logged to MLflow."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from fakenews.config import EvalConfig, ProjectConfig
from fakenews.evaluation.calibration import expected_calibration_error
from fakenews.evaluation.datasets import EvalData
from fakenews.evaluation.errors import confident_errors
from fakenews.evaluation.metrics import bootstrap_ci, classification_metrics
from fakenews.evaluation.plots import confusion_grid, reliability_grid
from fakenews.evaluation.protocol import Classifier, FloatArray, IntArray
from fakenews.tracking import flatten, start_run


@dataclass
class EvalReport:
    model: str
    strategy: str
    data_version: str
    metrics: dict[str, dict[str, float]]  # test set -> metric -> value
    predictions: dict[str, tuple[IntArray, FloatArray]]
    errors: pd.DataFrame

    def flat_metrics(self) -> dict[str, float]:
        """`test.macro_f1`-style keys for MLflow; NaN values (undefined metrics) are dropped."""
        return {
            f"{test_set}.{name}": value
            for test_set, values in self.metrics.items()
            for name, value in values.items()
            if not math.isnan(value)
        }


def _check_probabilities(p: FloatArray, n: int, model: str) -> None:
    if p.shape != (n,):
        raise ValueError(f"{model}.predict_proba returned shape {p.shape}, expected ({n},)")
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError(f"{model}.predict_proba returned values outside [0, 1]")


def evaluate(clf: Classifier, data: EvalData, cfg: EvalConfig, seed: int = 42) -> EvalReport:
    """Score a fitted classifier on every test set."""
    metrics: dict[str, dict[str, float]] = {}
    predictions: dict[str, tuple[IntArray, FloatArray]] = {}
    errors = []
    for name, df in data.tests.items():
        y = df["label"].to_numpy(dtype=np.int64)
        p = clf.predict_proba(df["title"].tolist())
        _check_probabilities(p, len(y), clf.name)
        values = classification_metrics(y, p, cfg.threshold)
        ci = bootstrap_ci(
            y,
            (p >= cfg.threshold).astype(np.int64),
            cfg.bootstrap_samples,
            cfg.confidence_level,
            seed,
        )
        for metric, (low, high) in ci.items():
            values[f"{metric}_ci_low"], values[f"{metric}_ci_high"] = low, high
        values["ece"] = expected_calibration_error(y, p, cfg.calibration_bins)
        metrics[name] = values
        predictions[name] = (y, p)
        if cfg.error_examples:
            errors.append(
                confident_errors(df, p, cfg.error_examples, cfg.threshold).assign(test_set=name)
            )

    if "test" in metrics and "test_neutral" in metrics:
        metrics["robustness"] = {
            "style_drop_macro_f1": metrics["test"]["macro_f1"] - metrics["test_neutral"]["macro_f1"]
        }
    return EvalReport(
        model=clf.name,
        strategy=data.strategy,
        data_version=data.data_version,
        metrics=metrics,
        predictions=predictions,
        errors=pd.concat(errors, ignore_index=True) if errors else pd.DataFrame(),
    )


def log_report(report: EvalReport, cfg: EvalConfig) -> None:
    """Metrics, figures, metrics.json and errors.csv into the active MLflow run."""
    mlflow.log_metrics(report.flat_metrics())
    mlflow.log_dict(report.metrics, "metrics.json")
    for name, figure in (
        ("confusion", confusion_grid(report.model, report.predictions, cfg.threshold)),
        ("calibration", reliability_grid(report.model, report.predictions, cfg.calibration_bins)),
    ):
        mlflow.log_figure(figure, f"figures/{name}.png")
        plt.close(figure)
    if not report.errors.empty:
        mlflow.log_text(report.errors.to_csv(index=False), "errors.csv")


def train_evaluate_log(
    clf: Classifier,
    data: EvalData,
    config: ProjectConfig,
    *,
    experiment: str = "baselines",
    model_family: str = "baseline",
    extra_tags: Mapping[str, str] | None = None,
    system_metrics: bool = False,
    on_fitted: Callable[[Classifier, EvalReport, str], None] | None = None,
    root: Path | None = None,
) -> EvalReport:
    """Fit on the strategy's training split, evaluate on every test set, log one MLflow run.

    ``on_fitted(clf, report, run_id)`` runs inside the MLflow run after evaluation, e.g. to save
    and register a model's weights.
    """
    tags = {
        "phase": "3",
        "leaderboard": "true",
        "model": clf.name,
        "model_family": model_family,
        "strategy": data.strategy,
        "data_version": data.data_version,
        **(extra_tags or {}),
    }
    with start_run(
        experiment,
        config,
        run_name=f"{clf.name} [{data.strategy}]",
        tags=tags,
        system_metrics=system_metrics,
        root=root,
    ) as run:
        start = time.perf_counter()
        clf.fit(data.train["title"].tolist(), data.train["label"].tolist())
        fit_seconds = time.perf_counter() - start
        mlflow.log_params(flatten(clf.params(), prefix="model."))
        report = evaluate(clf, data, config.eval, config.seed)
        mlflow.log_metric("fit_seconds", fit_seconds)
        log_report(report, config.eval)
        if on_fitted is not None:
            on_fitted(clf, report, run.info.run_id)
    return report
