"""Predictor logic with a fake scorer: no torch, runs in CI."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from fakenews.evaluation.protocol import FloatArray
from fakenews.inference import InvalidInputError, ModelMetadata, Predictor, Scorer
from fakenews.inference.predictor import MAX_CHARS


class FakeScorer:
    """Log-odds = +2 if the title mentions 'scandal', else -2; one token per word."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def logits(self, texts: Sequence[str]) -> FloatArray:
        self.seen.extend(texts)
        return np.array([2.0 if "scandal" in t.lower() else -2.0 for t in texts])

    def token_counts(self, texts: Sequence[str]) -> list[int]:
        return [len(t.split()) for t in texts]


def metadata(**overrides: object) -> ModelMetadata:
    values: dict[str, object] = {
        "model_name": "fakenews-classifier",
        "model_version": "4",
        "base_model": "Qwen/Qwen2.5-1.5B",
        "max_length": 8,
        "data_version": "abc",
        "split_strategy": "random",
        "created_at": "2026-12-07T00:00:00+00:00",
        **overrides,
    }
    return ModelMetadata.model_validate(values)


def test_fake_scorer_satisfies_protocol() -> None:
    assert isinstance(FakeScorer(), Scorer)


def test_labels_probabilities_and_order() -> None:
    preds = Predictor(FakeScorer(), metadata()).predict(["Budget passes", "Huge scandal", "Rain"])
    assert [p.label for p in preds] == ["true", "fake", "true"]
    assert preds[1].p_fake == pytest.approx(1 / (1 + np.exp(-2)))
    assert all(p.model_version == "4" and p.latency_ms >= 0 for p in preds)
    assert len({p.latency_ms for p in preds}) == 1  # one timing per request


def test_temperature_softens_but_keeps_labels() -> None:
    sharp = Predictor(FakeScorer(), metadata()).predict_one("scandal")
    soft = Predictor(FakeScorer(), metadata(temperature=4.0)).predict_one("scandal")
    assert soft.label == sharp.label == "fake"
    assert 0.5 < soft.p_fake < sharp.p_fake
    assert soft.p_fake == pytest.approx(1 / (1 + np.exp(-0.5)))


def test_threshold_from_metadata() -> None:
    p = Predictor(FakeScorer(), metadata(threshold=0.9)).predict_one("scandal")
    assert p.p_fake < 0.9 and p.label == "true"


def test_inputs_are_normalized_like_training() -> None:
    scorer = FakeScorer()
    fullwidth_full = "".join(map(chr, (0xFF26, 0xFF55, 0xFF4C, 0xFF4C)))  # "Full", full-width
    Predictor(scorer, metadata()).predict([f"  {fullwidth_full}width\t\ttitle  "])
    assert scorer.seen == ["Fullwidth title"]  # NFKC + collapsed whitespace


def test_truncation_flag() -> None:
    long = " ".join(["word"] * 9)
    preds = Predictor(FakeScorer(), metadata(max_length=8)).predict(["short title", long])
    assert [p.truncated for p in preds] == [False, True]


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_empty_input_rejected(bad: str) -> None:
    with pytest.raises(InvalidInputError, match=r"position\(s\) \[1\]"):
        Predictor(FakeScorer(), metadata()).predict(["fine", bad])


def test_overlong_input_rejected() -> None:
    with pytest.raises(InvalidInputError, match="headlines"):
        Predictor(FakeScorer(), metadata()).predict(["x" * (MAX_CHARS + 1)])


def test_empty_request_returns_nothing() -> None:
    assert Predictor(FakeScorer(), metadata()).predict([]) == []


def test_metadata_round_trip_and_validation(tmp_path: Path) -> None:
    meta = metadata(temperature=1.7, metrics={"test": {"macro_f1": 0.98}})
    meta.write(tmp_path)
    loaded = ModelMetadata.read(tmp_path)
    assert loaded == meta
    assert loaded.label_map == {0: "true", 1: "fake"}  # int keys survive JSON
    assert (tmp_path / "model_metadata.json").read_bytes().endswith(b"}\n")
    with pytest.raises(ValidationError):
        metadata(temperature=0)
    with pytest.raises(ValidationError):
        metadata(unknown_field=1)
    with pytest.raises(FileNotFoundError, match="package"):
        ModelMetadata.read(tmp_path / "missing")
