"""Train and evaluate every baseline on every split strategy, then regenerate the leaderboard.

Usage:
    uv run poe baselines
    uv run python -m fakenews.baselines.run --models tfidf_word_uncased --strategies temporal
"""

from __future__ import annotations

import argparse

from fakenews.baselines.models import BASELINES
from fakenews.config import load_config
from fakenews.evaluation.datasets import load_eval_data, load_manifest
from fakenews.evaluation.harness import train_evaluate_log
from fakenews.evaluation.leaderboard import fetch_runs, render_leaderboard
from fakenews.tracking import configure
from fakenews.utils import find_project_root

LEADERBOARD_EXPERIMENTS = ("baselines", "qlora")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--models", nargs="+", choices=sorted(BASELINES), default=list(BASELINES))
    parser.add_argument("--strategies", nargs="+", choices=["random", "temporal"])
    args = parser.parse_args()

    root = find_project_root()
    config = load_config(root / args.config)
    paths = config.paths.resolve(root)
    strategies = args.strategies or list(config.data.split_strategies)

    for strategy in strategies:
        data = load_eval_data(paths.processed_dir, strategy)
        for name in args.models:
            report = train_evaluate_log(BASELINES[name](config.seed), data, config, root=root)
            test, neutral = report.metrics["test"], report.metrics["test_neutral"]
            print(
                f"{strategy:<9} {name:<20} test F1 {test['macro_f1']:.3f}  "
                f"neutral F1 {neutral['macro_f1']:.3f}"
            )

    configure(config.tracking, root)
    data_version = load_manifest(paths.processed_dir)["data_version"]
    board = render_leaderboard(fetch_runs(LEADERBOARD_EXPERIMENTS, data_version), data_version)
    path = paths.reports_dir / "leaderboard.md"
    path.write_text(board, encoding="utf-8", newline=chr(10))
    print(f"leaderboard: {path}")


if __name__ == "__main__":
    main()
