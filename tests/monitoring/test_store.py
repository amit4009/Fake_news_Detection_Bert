from pathlib import Path

import pytest

from fakenews.monitoring.store import (
    LoggedPrediction,
    PredictionStore,
    UnknownPredictionError,
    read_predictions,
    snapshot,
)


def pred(pid: str, text: str = "Senate votes", label: str = "true") -> LoggedPrediction:
    return LoggedPrediction(
        prediction_id=pid,
        text=text,
        p_fake=0.9 if label == "fake" else 0.1,
        label=label,
        truncated=False,
        model_version="3",
        latency_ms=12.5,
    )


def test_hash_only_by_default(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "log.db")
    store.log([pred("a"), pred("b", "WOW huge SCANDAL", "fake")], request_id="r1", tag="t")
    store.close()
    df = read_predictions(tmp_path / "log.db")
    assert list(df["prediction_id"]) == ["a", "b"]
    assert df["text"].isna().all()
    assert df["text_sha256"].str.len().eq(64).all()
    assert list(df["n_words"]) == [2, 3]
    assert df["request_id"].eq("r1").all() and df["tag"].eq("t").all()
    assert df["true_label"].isna().all()


def test_raw_text_opt_in(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "log.db", log_raw_text=True)
    store.log([pred("a", "Senate votes")])
    store.close()
    assert read_predictions(tmp_path / "log.db")["text"].tolist() == ["Senate votes"]


def test_feedback_latest_wins(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "log.db")
    store.log([pred("a", label="fake")])
    assert store.add_feedback("a", "true") == "fake"
    assert store.add_feedback("a", "fake") == "fake"
    with pytest.raises(UnknownPredictionError):
        store.add_feedback("missing", "true")
    store.close()
    assert read_predictions(tmp_path / "log.db")["true_label"].tolist() == ["fake"]


def test_window_filters(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "log.db")
    store.log([pred("a")], tag="replay:val", ts=100.0)
    store.log([pred("b")], tag="replay:test", ts=200.0)
    store.log([pred("c")], tag="replay:test", ts=300.0)
    assert store.count() == 3
    store.close()
    db = tmp_path / "log.db"
    assert read_predictions(db, tag="replay:test")["prediction_id"].tolist() == ["b", "c"]
    assert read_predictions(db, since=150, until=300)["prediction_id"].tolist() == ["b"]


def test_duplicate_id_rejected(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "log.db")
    store.log([pred("a")])
    with pytest.raises(Exception, match="UNIQUE"):
        store.log([pred("a")])
    store.close()


def test_snapshot_of_a_live_log(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "live.db")  # still open: recent rows sit in the WAL
    store.log([pred("a"), pred("b")])
    store.add_feedback("a", "true")
    assert snapshot(tmp_path / "live.db", tmp_path / "copy.db") == 2
    store.close()
    copy = read_predictions(tmp_path / "copy.db")
    assert copy["prediction_id"].tolist() == ["a", "b"]
    assert copy["true_label"].tolist()[0] == "true"
