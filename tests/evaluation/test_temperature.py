"""Temperature scaling: recovers a known temperature and never changes predicted labels."""

import numpy as np
import pytest

from fakenews.evaluation.calibration import (
    binary_nll,
    expected_calibration_error,
    fit_temperature,
    sigmoid,
)


def synthetic(true_temperature: float, n: int = 20_000, seed: int = 0) -> tuple:
    """Labels drawn from sigmoid(z), reported as overconfident logits z * T."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2, n)
    y = (rng.random(n) < sigmoid(z)).astype(np.int64)
    return y, z * true_temperature


@pytest.mark.parametrize("true_t", [0.5, 1.0, 3.0])
def test_recovers_known_temperature(true_t: float) -> None:
    y, logits = synthetic(true_t)
    assert fit_temperature(y, logits) == pytest.approx(true_t, rel=0.05)


def test_scaling_lowers_nll_and_ece_but_keeps_labels() -> None:
    y, logits = synthetic(3.0)
    t = fit_temperature(y, logits)
    assert binary_nll(y, logits, t) < binary_nll(y, logits)
    before = expected_calibration_error(y, sigmoid(logits))
    after = expected_calibration_error(y, sigmoid(logits / t))
    assert after < before / 2
    np.testing.assert_array_equal(sigmoid(logits) >= 0.5, sigmoid(logits / t) >= 0.5)


def test_sigmoid_is_stable_for_extreme_logits() -> None:
    p = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(p, [0.0, 0.5, 1.0])
    assert np.isfinite(binary_nll(np.array([1, 0]), np.array([-1000.0, 1000.0])))


def test_temperature_stays_within_bounds() -> None:
    y = np.array([0, 1, 0, 1])
    logits = np.array([5.0, -5.0, 5.0, -5.0])  # confidently wrong: wants T -> infinity
    assert fit_temperature(y, logits, bounds=(0.05, 50.0)) == pytest.approx(50.0, rel=1e-3)
