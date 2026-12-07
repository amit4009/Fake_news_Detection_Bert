"""Metric functions checked against values computed by hand."""

import math

import numpy as np
import pytest
from sklearn.metrics import f1_score

from fakenews.evaluation.calibration import expected_calibration_error, reliability_curve
from fakenews.evaluation.metrics import bootstrap_ci, classification_metrics, confusion_counts

# 10 titles: 4 fake (1), 6 true (0)
Y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
P = np.array([0.9, 0.8, 0.4, 0.6, 0.1, 0.2, 0.7, 0.3, 0.1, 0.0])
# at 0.5: predicted fake = rows 0, 1, 3, 6 -> tp=3, fn=1, fp=1, tn=5


def test_confusion_counts_by_hand() -> None:
    assert confusion_counts(Y, (P >= 0.5).astype(int)) == (5, 1, 1, 3)


def test_classification_metrics_by_hand() -> None:
    m = classification_metrics(Y, P)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["f1_fake"] == pytest.approx(2 * 3 / (2 * 3 + 1 + 1))  # 0.75
    assert m["f1_true"] == pytest.approx(2 * 5 / (2 * 5 + 1 + 1))  # 0.8333
    assert m["macro_f1"] == pytest.approx((0.75 + 10 / 12) / 2)
    assert m["precision_fake"] == pytest.approx(0.75)
    assert m["recall_fake"] == pytest.approx(0.75)
    assert m["fake_share"] == pytest.approx(0.4)


def test_macro_f1_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    expected = f1_score(y, (p >= 0.5).astype(int), average="macro")
    assert classification_metrics(y, p)["macro_f1"] == pytest.approx(expected)


def test_auc_undefined_with_one_class() -> None:
    m = classification_metrics(np.zeros(5, dtype=int), np.full(5, 0.3))
    assert math.isnan(m["roc_auc"]) and math.isnan(m["pr_auc"])
    assert m["macro_f1"] == pytest.approx(0.5)  # f1_true = 1, f1_fake = 0 (no positives)


def test_majority_on_shifted_test_has_low_macro_f1() -> None:
    """Always predicting 'fake' on a 10%-fake set: high recall, terrible macro F1."""
    y = np.array([1] + [0] * 9)
    m = classification_metrics(y, np.ones(10))
    assert m["accuracy"] == pytest.approx(0.1)
    assert m["macro_f1"] == pytest.approx((2 / 11 + 0) / 2)


def test_bootstrap_ci_contains_point_and_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    pred = np.where(rng.random(2000) < 0.85, y, 1 - y)  # ~85% correct
    point = classification_metrics(y, pred.astype(float))["macro_f1"]
    ci = bootstrap_ci(y, pred, n_samples=500, seed=3)
    low, high = ci["macro_f1"]
    assert low < point < high
    assert ci == bootstrap_ci(y, pred, n_samples=500, seed=3)


def test_bootstrap_ci_narrows_with_more_data() -> None:
    rng = np.random.default_rng(2)

    def width(n: int) -> float:
        y = rng.integers(0, 2, n)
        pred = np.where(rng.random(n) < 0.8, y, 1 - y)
        low, high = bootstrap_ci(y, pred, n_samples=300)["accuracy"]
        return high - low

    assert width(20_000) < width(500)


def test_ece_zero_when_perfectly_calibrated() -> None:
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    p = np.array([0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75])
    assert expected_calibration_error(y, p, n_bins=4) == pytest.approx(0.0)


def test_ece_by_hand() -> None:
    # all predict 0.9 but only half are fake -> |0.5 - 0.9| = 0.4
    assert expected_calibration_error(np.array([1, 0]), np.array([0.9, 0.9])) == pytest.approx(0.4)


def test_reliability_curve_drops_empty_bins() -> None:
    curve = reliability_curve(np.array([0, 1]), np.array([0.05, 0.95]), n_bins=10)
    assert curve.counts.tolist() == [1, 1]
    assert curve.observed_rate.tolist() == [0.0, 1.0]
