import pandas as pd
import pytest

from fakenews.data.split import random_split, shared_window, temporal_split
from fakenews.data.validate import validate_no_overlap


def dataset(n: int = 200) -> pd.DataFrame:
    dates = pd.date_range("2016-01-01", periods=n // 2, freq="D")
    rows = [(f"true {i}", 0, d) for i, d in enumerate(dates)]
    rows += [(f"fake {i}", 1, d) for i, d in enumerate(dates)]
    df = pd.DataFrame(rows, columns=["title", "label", "date"])
    df["key"] = df["title"]
    return df


def test_random_split_sizes_stratification_and_no_overlap() -> None:
    splits = random_split(dataset(), val_size=0.15, test_size=0.15, seed=0)
    assert [len(s) for s in splits.values()] == [140, 30, 30]
    for part in splits.values():
        assert part["label"].mean() == pytest.approx(0.5)
    validate_no_overlap(splits)


def test_random_split_is_reproducible() -> None:
    a = random_split(dataset(), 0.15, 0.15, seed=1)["test"]["key"].tolist()
    b = random_split(dataset(), 0.15, 0.15, seed=1)["test"]["key"].tolist()
    assert a == b


def test_temporal_split_orders_by_day() -> None:
    splits, _ = temporal_split(dataset(), 0.15, 0.15)
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()
    assert len(train) + len(val) + len(test) == 200
    validate_no_overlap(splits)


def test_temporal_split_never_splits_a_day() -> None:
    df = dataset()
    df["date"] = df["date"].dt.normalize() + pd.to_timedelta(df.index % 24, unit="h")
    splits, _ = temporal_split(df, 0.15, 0.15)
    days = [set(s["date"].dt.normalize()) for s in splits.values()]
    assert not (days[0] & days[1]) and not (days[1] & days[2])


def test_temporal_split_uses_shared_window_and_drops_undated() -> None:
    df = dataset()
    early_fake = pd.DataFrame(
        {"title": ["old fake"], "label": [1], "date": [pd.Timestamp("2015-01-01")]}
    )
    undated = pd.DataFrame({"title": ["no date"], "label": [0], "date": [pd.NaT]})
    df = pd.concat([df, early_fake, undated], ignore_index=True)
    df["key"] = df["title"]

    assert shared_window(df)[0] == pd.Timestamp("2016-01-01")
    splits, window = temporal_split(df, 0.15, 0.15, overlap_only=True)
    kept = set(pd.concat(splits.values())["key"])
    assert "old fake" not in kept
    assert window.rows_dropped_outside_window == 1
    assert window.rows_dropped_no_date == 1

    splits_all, _ = temporal_split(df, 0.15, 0.15, overlap_only=False)
    assert "old fake" in set(splits_all["train"]["key"])
