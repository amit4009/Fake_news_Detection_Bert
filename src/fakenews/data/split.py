"""Leak-free train/validation/test splits: random (stratified) and temporal."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class TemporalWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    rows_dropped_no_date: int
    rows_dropped_outside_window: int


def random_split(
    df: pd.DataFrame, val_size: float, test_size: float, seed: int
) -> dict[str, pd.DataFrame]:
    """Stratified random split by label."""
    train, temp = train_test_split(
        df, test_size=val_size + test_size, stratify=df["label"], random_state=seed
    )
    val, test = train_test_split(
        temp,
        test_size=test_size / (val_size + test_size),
        stratify=temp["label"],
        random_state=seed,
    )
    return {"train": train, "val": val, "test": test}


def shared_window(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The date range covered by every label: latest first date to earliest last date."""
    by_label = df.dropna(subset=["date"]).groupby("label")["date"]
    return by_label.min().max(), by_label.max().min()


def temporal_split(
    df: pd.DataFrame, val_size: float, test_size: float, overlap_only: bool = True
) -> tuple[dict[str, pd.DataFrame], TemporalWindow]:
    """Oldest articles for training, newest for testing.

    Cuts happen on day boundaries, so stories from the same day never sit on both sides of a cut.
    With ``overlap_only``, rows outside the window shared by both labels are dropped first;
    otherwise the date alone would predict the label (e.g. every 2015 article is fake).
    """
    dated = df.dropna(subset=["date"])
    no_date = len(df) - len(dated)
    start, end = shared_window(dated)
    if overlap_only:
        windowed = dated[(dated["date"] >= start) & (dated["date"] <= end)]
    else:
        windowed = dated
        start, end = dated["date"].min(), dated["date"].max()
    windowed = windowed.sort_values(["date", "key"], kind="stable")

    day = windowed["date"].dt.normalize()
    share_by_day = day.value_counts(normalize=True).sort_index().cumsum()
    train_end = share_by_day[share_by_day >= 1 - val_size - test_size].index[0]
    val_end = share_by_day[share_by_day >= 1 - test_size].index[0]
    splits = {
        "train": windowed[day <= train_end],
        "val": windowed[(day > train_end) & (day <= val_end)],
        "test": windowed[day > val_end],
    }
    window = TemporalWindow(
        start=start,
        end=end,
        rows_dropped_no_date=no_date,
        rows_dropped_outside_window=len(dated) - len(windowed),
    )
    return splits, window
