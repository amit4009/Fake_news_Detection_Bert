"""Log the Phase 0 notebook results to MLflow as the first runs of the "baselines" experiment.

The models are not re-trained here: this records the numbers produced by
notebooks/01_eda_and_baselines.ipynb (saved in reports/phase0_results.csv), so every later
model is compared against the baselines in the MLflow UI. Runs are tagged backfilled=true.
Re-running is safe: models that already have a backfilled run are skipped.

Usage:
    uv run poe backfill-phase0
"""

from __future__ import annotations

import argparse
import re

import mlflow
import pandas as pd

from fakenews.config import load_config
from fakenews.tracking import configure, start_run
from fakenews.utils import find_project_root

EXPERIMENT = "baselines"
SOURCE = "notebooks/01_eda_and_baselines.ipynb"


def metric_name(column: str) -> str:
    """'style-neutral macro F1' -> 'style_neutral_macro_f1'."""
    return re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    root = find_project_root()
    config = load_config(root / args.config)
    results = pd.read_csv(root / "reports" / "phase0_results.csv")
    figures = sorted((root / "reports" / "figures").glob("phase0_*.png"))

    configure(config.tracking, root)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    done: set[str] = set()
    if experiment is not None:
        existing = mlflow.search_runs(
            [experiment.experiment_id], filter_string="tags.backfilled = 'true'"
        )
        done = set(existing["tags.mlflow.runName"]) if not existing.empty else set()

    for row in results.to_dict("records"):
        model = str(row.pop("model"))
        if model in done:
            print(f"skip (already logged): {model}")
            continue
        tags = {"phase": "0", "source": SOURCE, "backfilled": "true", "model_family": "baseline"}
        with start_run(EXPERIMENT, config, run_name=model, params={"model": model}, tags=tags):
            mlflow.log_metrics({metric_name(k): float(v) for k, v in row.items()})
            mlflow.log_artifact(str(root / "reports" / "phase0_results.csv"))
            for figure in figures:
                mlflow.log_artifact(str(figure), artifact_path="figures")
        print(f"logged: {model}")


if __name__ == "__main__":
    main()
