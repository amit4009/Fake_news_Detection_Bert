"""reports/leaderboard.md, generated from MLflow runs. Never edited by hand."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import mlflow
import pandas as pd

from fakenews.config import ProjectConfig
from fakenews.data.card import md_table
from fakenews.evaluation.datasets import load_manifest
from fakenews.tracking import configure

LEADERBOARD_EXPERIMENTS = ("baselines", "qlora")

COLUMNS = {
    "test.macro_f1": "Test macro F1",
    "test_neutral.macro_f1": "Style-neutral F1",
    "robustness.style_drop_macro_f1": "Style drop",
    "ood_politifact.macro_f1": "PolitiFact F1",
    "ood_gossipcop.macro_f1": "GossipCop F1",
    "test.pr_auc": "Test PR-AUC",
    "test.ece": "Test ECE",
}
STRATEGY_TITLES = {"random": "Random split", "temporal": "Temporal split"}


def fetch_runs(experiments: Sequence[str], data_version: str) -> pd.DataFrame:
    """Leaderboard runs on the current data version, newest first."""
    names = [e for e in experiments if mlflow.get_experiment_by_name(e) is not None]
    if not names:
        return pd.DataFrame()
    runs = mlflow.search_runs(
        experiment_names=names,
        filter_string=f"tags.leaderboard = 'true' and tags.data_version = '{data_version}'",
        order_by=["attributes.start_time DESC"],
    )
    assert isinstance(runs, pd.DataFrame)
    return runs


def _fmt(value: object, digits: int = 3) -> str:
    return "n/a" if pd.isna(value) else f"{float(value):.{digits}f}"  # type: ignore[arg-type]


def render_leaderboard(runs: pd.DataFrame, data_version: str) -> str:
    """One table per split strategy, one row per model (its latest run), best robust F1 first."""
    lines = [
        "# Leaderboard",
        f"_Generated from MLflow runs on data version `{data_version}`. Do not edit by hand. "
        "Regenerate with `uv run poe baselines`._",
        "Macro F1 is the main metric; accuracy is not shown because the temporal test set is "
        "only ~11% fake. 95% bootstrap confidence intervals in brackets. *Style drop* is test "
        "minus style-neutral macro F1: how much a model relies on capitals, tags and curly "
        "quotes. ECE is expected calibration error (lower is better).",
    ]
    if runs.empty:
        return "\n\n".join([*lines, "_No runs yet._"]) + "\n"

    latest = runs.drop_duplicates(["tags.model", "tags.strategy"], keep="first")
    for strategy in sorted(latest["tags.strategy"].unique()):
        # Ties (e.g. majority and regex both 0.350) are broken by model name, so the table
        # doesn't reorder depending on which run happens to be newest.
        part = latest[latest["tags.strategy"] == strategy].sort_values(
            ["metrics.test_neutral.macro_f1", "tags.model"], ascending=[False, True]
        )
        rows = []
        for _, run in part.iterrows():
            ci = (
                f" [{_fmt(run.get('metrics.test.macro_f1_ci_low'))}, "
                f"{_fmt(run.get('metrics.test.macro_f1_ci_high'))}]"
            )
            cells = [f"`{run['tags.model']}`"]
            for key in COLUMNS:
                cell = _fmt(run.get(f"metrics.{key}"))
                cells.append(cell + ci if key == "test.macro_f1" else cell)
            rows.append(cells)
        lines += [
            f"## {STRATEGY_TITLES.get(strategy, strategy)}",
            md_table(["Model", *COLUMNS.values()], rows),
        ]
    return "\n\n".join(lines) + "\n"


def write_leaderboard(config: ProjectConfig, root: Path) -> Path:
    """Regenerate reports/leaderboard.md from every leaderboard run on the current data."""
    paths = config.paths.resolve(root)
    configure(config.tracking, root)
    data_version = load_manifest(paths.processed_dir)["data_version"]
    board = render_leaderboard(fetch_runs(LEADERBOARD_EXPERIMENTS, data_version), data_version)
    path = paths.reports_dir / "leaderboard.md"
    path.write_text(board, encoding="utf-8", newline=chr(10))
    return path
