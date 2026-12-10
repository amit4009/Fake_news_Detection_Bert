"""Turn a registered model version into a servable release, promote it, or try it out.

Usage:
    uv run poe release package --version 4   # calibrate + write model_metadata.json
    uv run poe release promote --version 4   # move the `champion` alias (rollback = old version)
    uv run poe release predict "Some headline" "Another headline"

``package`` reloads the adapter exactly as it will be served, re-scores every evaluation set,
checks the scores match the training run's evaluation (parity), fits a temperature on the
style-neutral validation set, and records ECE / log loss before and after on every set. The
metadata file is added to the registered version's artifact folder, so
``models:/fakenews-classifier@champion`` always downloads weights *and* their metadata.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import numpy as np
from mlflow import MlflowClient

from fakenews.config import ProjectConfig, load_config
from fakenews.data.shortcuts import neutralize
from fakenews.evaluation.calibration import (
    binary_nll,
    expected_calibration_error,
    fit_temperature,
    sigmoid,
)
from fakenews.evaluation.datasets import load_eval_data
from fakenews.evaluation.metrics import classification_metrics
from fakenews.evaluation.plots import reliability_grid
from fakenews.evaluation.protocol import FloatArray, IntArray
from fakenews.inference.metadata import FILENAME, ModelMetadata
from fakenews.tracking import configure, start_run
from fakenews.training.registry import CHAMPION, promote, version_for_alias
from fakenews.utils import find_project_root

LogitSets = Mapping[str, tuple[IntArray, FloatArray]]  # set name -> (labels, log-odds)
PARITY_TOLERANCE = 0.002  # macro F1; bf16 batch composition can flip a handful of borderline rows


def calibration_report(
    sets: LogitSets, temperature: float, n_bins: int = 15
) -> dict[str, dict[str, float]]:
    """Per set: macro F1 (unchanged by temperature), and ECE / log loss before and after."""
    report = {}
    for name, (y, z) in sets.items():
        p_raw, p_cal = sigmoid(z), sigmoid(z / temperature)
        report[name] = {
            "macro_f1": classification_metrics(y, p_cal)["macro_f1"],
            "ece_before": expected_calibration_error(y, p_raw, n_bins),
            "ece_after": expected_calibration_error(y, p_cal, n_bins),
            "nll_before": binary_nll(y, z),
            "nll_after": binary_nll(y, z, temperature),
        }
    return report


def _fmt_report(report: Mapping[str, Mapping[str, float]], temperature: float) -> str:
    lines = [
        f"temperature = {temperature:.3f}",
        f"{'set':<16}{'macro F1':>9}{'ECE before':>12}{'ECE after':>11}"
        f"{'NLL before':>12}{'NLL after':>11}",
    ]
    for name, m in report.items():
        lines.append(
            f"{name:<16}{m['macro_f1']:>9.3f}{m['ece_before']:>12.3f}{m['ece_after']:>11.3f}"
            f"{m['nll_before']:>12.3f}{m['nll_after']:>11.3f}"
        )
    return chr(10).join(lines)


def _param(params: Mapping[str, str], key: str) -> Any:
    value = params.get(key)
    return None if value in (None, "None") else value


def package(config: ProjectConfig, root: Path, version: str, fit_on: str) -> ModelMetadata:
    from fakenews.inference.loading import load_predictor  # needs torch

    client = MlflowClient()
    name = config.tracking.registered_model
    mv = client.get_model_version(name, version)
    assert mv.run_id is not None
    run = client.get_run(mv.run_id)
    params, tags = run.data.params, run.data.tags
    strategy = params["qlora.split_strategy"]

    release_dir = root / "outputs" / "releases" / f"v{version}"
    adapter_dir = Path(
        mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path="adapter", dst_path=str(release_dir)
        )
    )
    base = {
        "model_name": name,
        "model_version": version,
        "run_id": mv.run_id,
        "base_model": params["qlora.base_model"],
        "base_revision": _param(params, "qlora.revision"),
        "format": "adapter",
        "quantize_4bit": params["qlora.quantize_4bit"] == "True",
        "max_length": int(params["qlora.max_length"]),
        "threshold": config.eval.threshold,
        "data_version": tags["data_version"],
        "split_strategy": strategy,
        "git_commit": tags.get("git.commit"),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    ModelMetadata(**base).write(adapter_dir)  # provisional (T = 1) so the loader can read it
    predictor = load_predictor(adapter_dir, batch_size=int(params["qlora.eval_batch_size"]))

    data = load_eval_data(config.paths.resolve(root).processed_dir, strategy)
    frames = {
        "val": data.val,
        "val_neutral": data.val.assign(title=data.val["title"].map(neutralize)),
        **data.tests,
    }
    sets: dict[str, tuple[IntArray, FloatArray]] = {}
    for set_name, df in frames.items():
        print(f"scoring {set_name} ({len(df):,} titles)")
        y = df["label"].to_numpy(dtype=np.int64)
        sets[set_name] = (y, predictor.scorer.logits(df["title"].tolist()))

    # Parity: the release must score like the training run's evaluation did.
    parity = {
        s: abs(
            classification_metrics(sets[s][0], sigmoid(sets[s][1]))["macro_f1"]
            - run.data.metrics[f"{s}.macro_f1"]
        )
        for s in data.tests
    }
    worst = max(parity.values())
    print(f"parity with training-run evaluation: max |delta macro F1| = {worst:.4f}")
    if worst > PARITY_TOLERANCE:
        raise RuntimeError(f"release does not reproduce the training evaluation: {parity}")

    y_fit, z_fit = sets[fit_on]
    temperature = fit_temperature(y_fit, z_fit)
    report = calibration_report(sets, temperature, config.eval.calibration_bins)
    print(_fmt_report(report, temperature))

    metrics = {k: {m: round(v, 5) for m, v in r.items()} for k, r in report.items()}
    meta = ModelMetadata(
        **base, temperature=temperature, temperature_fit_on=fit_on, metrics=metrics
    )
    meta_path = meta.write(adapter_dir)

    with start_run(
        "releases",
        config,
        run_name=f"package v{version}",
        tags={"phase": "5", "model_version": version, "training_run": mv.run_id},
        root=root,
    ):
        mlflow.log_param("temperature_fit_on", fit_on)
        mlflow.log_metric("temperature", temperature)
        mlflow.log_metric("parity_max_delta_macro_f1", worst)
        mlflow.log_metrics({f"{s}.{m}": v for s, r in report.items() for m, v in r.items()})
        mlflow.log_artifact(str(meta_path))
        for when, temp in (("before", 1.0), ("after", temperature)):
            preds = {s: (y, sigmoid(z / temp)) for s, (y, z) in sets.items() if s != "val"}
            fig = reliability_grid(f"v{version} {when} temperature scaling", preds)
            mlflow.log_figure(fig, f"figures/calibration_{when}.png")
            plt.close(fig)

    # Attach the metadata to the registered version's artifacts and tag the version.
    client.log_artifact(mv.run_id, str(meta_path), artifact_path="adapter")
    for key, value in {
        "packaged": "true",
        "temperature": f"{temperature:.4f}",
        "test_neutral_ece": f"{report['test_neutral']['ece_after']:.4f}",
    }.items():
        client.set_model_version_tag(name, version, key, value)
    print(f"release v{version}: {adapter_dir}")
    return meta


def promote_version(config: ProjectConfig, version: str, alias: str) -> None:
    name = config.tracking.registered_model
    mv = MlflowClient().get_model_version(name, version)
    if mv.tags.get("packaged") != "true":
        raise RuntimeError(f"v{version} has no {FILENAME}; run: uv run poe release package")
    previous = version_for_alias(name, alias)
    promote(name, version, alias)
    print(
        f"{name}@{alias}: v{previous} -> v{version}" if previous else f"{name}@{alias} = v{version}"
    )


def predict_cli(root: Path, source: str, texts: list[str]) -> None:
    from fakenews.inference.loading import load_predictor  # needs torch

    predictor = load_predictor(source, cache_dir=root / "outputs" / "cache")
    for text, pred in zip(texts, predictor.predict(texts), strict=True):
        print(json.dumps({"text": text, **pred.as_dict()}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", default="configs/base.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    p_pkg = sub.add_parser("package", help="calibrate a registered version and write its metadata")
    p_pkg.add_argument("--version", required=True)
    p_pkg.add_argument("--fit-on", default="val_neutral", choices=["val", "val_neutral"])
    p_pro = sub.add_parser("promote", help="point an alias (default champion) at a version")
    p_pro.add_argument("--version", required=True)
    p_pro.add_argument("--alias", default=CHAMPION)
    p_pre = sub.add_parser("predict", help="classify headlines with a released model")
    p_pre.add_argument("texts", nargs="+")
    p_pre.add_argument("--source", default=None, help="models:/ URI or folder (default: @champion)")
    args = parser.parse_args()

    root = find_project_root()
    config = load_config(root / args.config)
    configure(config.tracking, root)
    if args.command == "package":
        package(config, root, args.version, args.fit_on)
    elif args.command == "promote":
        promote_version(config, args.version, args.alias)
    else:
        source = args.source or f"models:/{config.tracking.registered_model}@{CHAMPION}"
        predict_cli(root, source, args.texts)


if __name__ == "__main__":
    main()
