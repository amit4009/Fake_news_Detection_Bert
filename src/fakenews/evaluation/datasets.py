"""Loading the Phase 2 datasets for evaluation, with a lineage check against the manifest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fakenews.data.validate import content_hash

# Display order in reports; OOD sets are shared by every split strategy.
TEST_SETS = ("test", "test_neutral", "ood_politifact", "ood_gossipcop")


@dataclass(frozen=True)
class EvalData:
    strategy: str
    data_version: str
    train: pd.DataFrame
    val: pd.DataFrame
    tests: dict[str, pd.DataFrame]


def load_manifest(processed_dir: Path) -> dict[str, Any]:
    path = processed_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Build the data first: uv run poe data")
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


def _read(processed_dir: Path, name: str, manifest: dict[str, Any]) -> pd.DataFrame:
    """Read a split and check its content hash matches the manifest (no silent data drift)."""
    df = pd.read_parquet(processed_dir / f"{name}.parquet")
    expected = manifest["files"][name]["sha256"]
    if content_hash(df) != expected:
        raise ValueError(f"{name}.parquet does not match manifest.json; rebuild: uv run poe data")
    return df


def load_eval_data(processed_dir: Path, strategy: str) -> EvalData:
    manifest = load_manifest(processed_dir)
    tests = {
        "test": _read(processed_dir, f"{strategy}/test", manifest),
        "test_neutral": _read(processed_dir, f"{strategy}/test_neutral", manifest),
    }
    for name in manifest["files"]:
        if name.startswith("ood/"):
            tests[f"ood_{name.removeprefix('ood/')}"] = _read(processed_dir, name, manifest)
    return EvalData(
        strategy=strategy,
        data_version=manifest["data_version"],
        train=_read(processed_dir, f"{strategy}/train", manifest),
        val=_read(processed_dir, f"{strategy}/val", manifest),
        tests=tests,
    )
