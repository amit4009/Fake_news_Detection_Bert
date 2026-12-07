"""Checks every split must pass before it is written. Failures stop the build."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from itertools import combinations

import pandas as pd

REQUIRED_COLUMNS = ("title", "label", "key")


class DataValidationError(ValueError):
    """A split broke one of the data contracts."""


def validate_frame(df: pd.DataFrame, name: str) -> None:
    """Schema and content checks for one split."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name}: missing columns {missing}")
    if df.empty:
        raise DataValidationError(f"{name}: no rows")
    bad_labels = set(df["label"].unique()) - {0, 1}
    if bad_labels:
        raise DataValidationError(f"{name}: labels must be 0 or 1, found {sorted(bad_labels)}")
    if (df["title"].str.strip().str.len() == 0).any():
        raise DataValidationError(f"{name}: empty titles")
    if df["key"].duplicated().any():
        raise DataValidationError(f"{name}: {int(df['key'].duplicated().sum())} duplicate titles")
    if df["label"].nunique() < 2:
        raise DataValidationError(f"{name}: only one class present")


def validate_no_overlap(splits: Mapping[str, pd.DataFrame]) -> None:
    """No normalized title may appear in two splits."""
    for (a_name, a), (b_name, b) in combinations(splits.items(), 2):
        shared = set(a["key"]) & set(b["key"])
        if shared:
            raise DataValidationError(
                f"{len(shared)} titles shared between {a_name} and {b_name}, "
                f"e.g. {sorted(shared)[:3]}"
            )


def content_hash(df: pd.DataFrame) -> str:
    """SHA-256 of the (label, title) rows in order. Stable across pandas/pyarrow versions."""
    digest = hashlib.sha256()
    for label, title in zip(df["label"], df["title"], strict=True):
        digest.update(f"{int(label)}\t{title}\n".encode())
    return digest.hexdigest()
