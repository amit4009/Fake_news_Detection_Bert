"""Calibration: does a predicted probability of 0.8 mean "right 80% of the time"?

The API returns probabilities, so they need to mean something. Label shift (56.7% fake in
temporal training vs 10.9% in its test) is a classic cause of miscalibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fakenews.evaluation.protocol import FloatArray, IntArray


@dataclass(frozen=True)
class ReliabilityCurve:
    """Per-bin mean predicted P(fake), observed fake rate and row count (empty bins removed)."""

    mean_predicted: FloatArray
    observed_rate: FloatArray
    counts: IntArray


def reliability_curve(y_true: IntArray, p_fake: FloatArray, n_bins: int = 15) -> ReliabilityCurve:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p_fake, edges[1:-1], right=True), 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    sum_p = np.bincount(bins, weights=p_fake, minlength=n_bins)
    sum_y = np.bincount(bins, weights=y_true.astype(np.float64), minlength=n_bins)
    keep = counts > 0
    return ReliabilityCurve(
        mean_predicted=sum_p[keep] / counts[keep],
        observed_rate=sum_y[keep] / counts[keep],
        counts=counts[keep].astype(np.int64),
    )


def expected_calibration_error(y_true: IntArray, p_fake: FloatArray, n_bins: int = 15) -> float:
    """Weighted mean |observed fake rate - mean predicted P(fake)| over equal-width bins."""
    curve = reliability_curve(y_true, p_fake, n_bins)
    weights = curve.counts / curve.counts.sum()
    return float(np.sum(weights * np.abs(curve.observed_rate - curve.mean_predicted)))


# ---------------------------------------------------------------- temperature scaling
def sigmoid(z: FloatArray) -> FloatArray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=np.float64)
    out: FloatArray = np.exp(-np.logaddexp(0.0, -z))
    return out


def binary_nll(y_true: IntArray, logits: FloatArray, temperature: float = 1.0) -> float:
    """Mean negative log-likelihood (log loss) of sigmoid(logits / temperature)."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    y = np.asarray(y_true, dtype=np.float64)
    # -log sigmoid(z) = logaddexp(0, -z); -log(1 - sigmoid(z)) = logaddexp(0, z)
    return float(np.mean(y * np.logaddexp(0.0, -z) + (1 - y) * np.logaddexp(0.0, z)))


def fit_temperature(
    y_true: IntArray,
    logits: FloatArray,
    bounds: tuple[float, float] = (0.05, 50.0),
    tol: float = 1e-6,
) -> float:
    """Temperature T minimizing validation log loss of sigmoid(logits / T).

    One scalar, so it never changes which side of 0.5 a prediction falls on (accuracy and
    F1 at threshold 0.5 are unchanged); it only stretches or squeezes confidence. The loss is
    convex in 1/T, so a golden-section search on 1/T finds the global minimum.
    """
    lo, hi = 1.0 / bounds[1], 1.0 / bounds[0]

    def loss(inv_t: float) -> float:
        return binary_nll(y_true, logits, 1.0 / inv_t)

    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = loss(c), loss(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = loss(d)
    return float(1.0 / ((a + b) / 2.0))
