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
