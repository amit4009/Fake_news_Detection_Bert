import pandas as pd
import pytest

from fakenews.data.validate import (
    DataValidationError,
    content_hash,
    validate_frame,
    validate_no_overlap,
)


def good() -> pd.DataFrame:
    return pd.DataFrame({"title": ["a b", "c d"], "label": [0, 1], "key": ["a b", "c d"]})


def test_valid_frame_passes() -> None:
    validate_frame(good(), "ok")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda df: df.drop(columns="key"), "missing columns"),
        (lambda df: df.iloc[0:0], "no rows"),
        (lambda df: df.assign(label=[0, 2]), "labels must be 0 or 1"),
        (lambda df: df.assign(title=["a b", "  "]), "empty titles"),
        (lambda df: df.assign(key=["x", "x"]), "duplicate titles"),
        (lambda df: df.assign(label=[1, 1]), "only one class"),
    ],
)
def test_invalid_frames_are_rejected(change, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(DataValidationError, match=message):
        validate_frame(change(good()), "bad")


def test_overlap_between_splits_is_rejected() -> None:
    other = good().assign(key=["c d", "e f"])
    with pytest.raises(DataValidationError, match="shared between train and test"):
        validate_no_overlap({"train": good(), "test": other})


def test_content_hash_is_stable_and_order_sensitive() -> None:
    df = good()
    assert content_hash(df) == content_hash(df.copy())
    assert content_hash(df) != content_hash(df.iloc[::-1])
    assert content_hash(df) != content_hash(df.assign(label=[1, 0]))
