"""Build every dataset the project uses, validate it, and log it to MLflow.

Outputs (under data/processed/):
    <strategy>/train.parquet, val.parquet, test.parquet, test_neutral.parquet
        for each split strategy in the config (random, temporal)
    ood/<source>.parquet         FakeNewsNet out-of-domain test sets
    manifest.json                hashes, row counts, settings and git commit
and reports/data_card.md.

Usage:
    uv run poe data
    uv run python -m fakenews.data.build --config configs/base.yaml --no-download
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from fakenews.config import ProjectConfig, load_config
from fakenews.data.card import render_card
from fakenews.data.clean import clean_and_dedupe
from fakenews.data.io import load_isot, verify_raw_files
from fakenews.data.ood import download_fakenewsnet, load_ood_source, remove_seen
from fakenews.data.shortcuts import neutralize, probe_rates
from fakenews.data.split import random_split, temporal_split
from fakenews.data.validate import content_hash, validate_frame, validate_no_overlap
from fakenews.tracking import git_info, start_run
from fakenews.utils import find_project_root, seed_everything

KEEP_COLUMNS = ["title", "label", "key", "date"]
LF = chr(10)


def describe(df: pd.DataFrame) -> dict[str, Any]:
    info: dict[str, Any] = {
        "rows": len(df),
        "fake_share": round(float(df["label"].mean()), 4),
        "sha256": content_hash(df),
    }
    if "date" in df and df["date"].notna().any():
        info["date_min"] = str(df["date"].min().date())
        info["date_max"] = str(df["date"].max().date())
    return info


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(path, index=False)


def build(
    config: ProjectConfig, root: Path, download: bool = True
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run the pipeline. Returns the manifest and the style-cue probe table."""
    seed_everything(config.seed)
    paths = config.paths.resolve(root)
    cfg = config.data

    raw_sha256 = verify_raw_files(paths.raw_dir, cfg)
    clean, stats = clean_and_dedupe(load_isot(paths.raw_dir, cfg))
    clean = clean[KEEP_COLUMNS]  # subject and body text leak the label; never written out
    probes = probe_rates(clean)

    files: dict[str, dict[str, Any]] = {}
    temporal_window: dict[str, Any] | None = None
    for strategy in cfg.split_strategies:
        if strategy == "random":
            splits = random_split(clean, cfg.val_size, cfg.test_size, config.seed)
        else:
            splits, window = temporal_split(
                clean, cfg.val_size, cfg.test_size, cfg.temporal_overlap_only
            )
            temporal_window = {
                "start": str(window.start.date()),
                "end": str(window.end.date()),
                "rows_dropped_no_date": window.rows_dropped_no_date,
                "rows_dropped_outside_window": window.rows_dropped_outside_window,
            }
        validate_no_overlap(splits)
        splits["test_neutral"] = splits["test"].assign(
            title=splits["test"]["title"].map(neutralize)
        )
        for name, frame in splits.items():
            validate_frame(frame, f"{strategy}/{name}")
            write(frame, paths.processed_dir / strategy / f"{name}.parquet")
            files[f"{strategy}/{name}"] = describe(frame)

    ood_report: dict[str, dict[str, int]] = {}
    if cfg.ood_sources:
        ood_dir = paths.raw_dir / cfg.ood_subdir
        if download:
            download_fakenewsnet(ood_dir, cfg.ood_sources)
        seen = set(clean["key"])
        for source in cfg.ood_sources:
            raw_ood = load_ood_source(ood_dir, source)
            ood, removed = remove_seen(raw_ood, seen)
            validate_frame(ood, f"ood/{source}")
            write(ood, paths.processed_dir / "ood" / f"{source}.parquet")
            files[f"ood/{source}"] = describe(ood)
            ood_report[source] = {
                "rows_before": len(raw_ood),
                "removed_seen": removed,
                "rows_after": len(ood),
            }

    version_digest = hashlib.sha256(
        json.dumps({k: v["sha256"] for k, v in files.items()}, sort_keys=True).encode()
    ).hexdigest()
    manifest: dict[str, Any] = {
        "data_version": version_digest[:12],
        "git": git_info(root),
        "config": config.data.model_dump(mode="json"),
        "seed": config.seed,
        "raw_sha256": raw_sha256,
        "dedupe": stats.as_dict(),
        "temporal_window": temporal_window,
        "ood": ood_report,
        "files": files,
    }
    # newline=LF so files are identical on Windows and Linux
    (paths.processed_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8", newline=LF
    )
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    (paths.reports_dir / "data_card.md").write_text(
        render_card(manifest, probes), encoding="utf-8", newline=LF
    )
    return manifest, probes


def log_to_mlflow(manifest: dict[str, Any], probes: pd.DataFrame, root: Path) -> None:
    """Metrics per file, plus the manifest, data card and probe table as artifacts."""
    metrics: dict[str, float] = {f"dedupe.{k}": float(v) for k, v in manifest["dedupe"].items()}
    for name, info in manifest["files"].items():
        safe = name.replace("/", ".")
        metrics[f"{safe}.rows"] = float(info["rows"])
        metrics[f"{safe}.fake_share"] = float(info["fake_share"])
    mlflow.log_metrics(metrics)
    mlflow.set_tag("data_version", manifest["data_version"])
    mlflow.log_dict(manifest, "manifest.json")
    mlflow.log_text(probes.to_csv(), "style_cue_rates.csv")
    mlflow.log_artifact(str(root / "reports" / "data_card.md"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate all datasets.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--no-download", action="store_true", help="Use FakeNewsNet files already on disk"
    )
    args = parser.parse_args()

    root = find_project_root()
    config = load_config(root / args.config)
    with start_run("data", config, run_name="build", tags={"phase": "2"}, root=root):
        manifest, probes = build(config, root, download=not args.no_download)
        log_to_mlflow(manifest, probes, root)

    print(f"data version {manifest['data_version']}")
    for name, info in manifest["files"].items():
        print(f"  {name:<24} {info['rows']:>7,} rows  {info['fake_share']:.1%} fake")
    print(f"data card: {root / 'reports' / 'data_card.md'}")


if __name__ == "__main__":
    main()
