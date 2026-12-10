import json
import math

import numpy as np
import pandas as pd
import pytest

from fakenews.config import MonitoringConfig
from fakenews.monitoring.drift import EPS, compare, domain_auc, oov_rate, psi

pytest.importorskip("sklearn")

NEWS = [
    "senate",
    "house",
    "vote",
    "bill",
    "budget",
    "court",
    "ruling",
    "minister",
    "talks",
    "election",
    "tax",
    "trade",
]
GOSSIP = [
    "kardashian",
    "wedding",
    "dress",
    "star",
    "baby",
    "reality",
    "show",
    "dating",
    "jenner",
    "singer",
    "album",
]


def titles(words: list[str], n: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series([" ".join(rng.choice(words, size=6)) for _ in range(n)])


def window(texts: pd.Series, fake_share: float, seed: int, length_shift: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(texts)
    fake = rng.random(n) < fake_share
    return pd.DataFrame(
        {
            "text": texts,
            "n_chars": rng.normal(70 + length_shift, 15, n),
            "n_words": rng.integers(8, 14, n) + length_shift // 6,
            "upper_share": rng.beta(2, 8, n),
            "p_fake": np.where(fake, rng.uniform(0.6, 1, n), rng.uniform(0, 0.4, n)),
            "label": np.where(fake, "fake", "true"),
        }
    )


def test_psi_identical_is_zero() -> None:
    x = np.arange(100.0)
    assert psi(x, x, bins=10) == pytest.approx(0.0)


def test_psi_by_hand() -> None:
    # Two bins split at the reference median; the current window falls entirely in the first.
    reference = np.arange(100.0)
    current = np.zeros(50)
    expected = (1 - 0.5) * math.log(1 / 0.5) + (EPS - 0.5) * math.log(EPS / 0.5)
    assert psi(reference, current, bins=2) == pytest.approx(expected)


def test_psi_handles_tied_values() -> None:
    reference = np.r_[np.zeros(90), np.ones(10)]  # deciles collapse to a few distinct edges
    assert psi(reference, reference, bins=10) == pytest.approx(0.0)
    assert psi(reference, np.ones(100), bins=10) > 1


def test_oov_rate() -> None:
    assert oov_rate({"senate", "votes"}, pd.Series(["Senate votes", "Senate sleeps"])) == 0.25


def test_domain_auc_separates_topics() -> None:
    same = domain_auc(titles(NEWS, 400, 1), titles(NEWS, 400, 2), folds=5, seed=0)
    different = domain_auc(titles(NEWS, 400, 1), titles(GOSSIP, 400, 2), folds=5, seed=0)
    assert same < 0.65
    assert different > 0.95


def test_compare_in_domain_has_no_drift() -> None:
    report = compare(
        window(titles(NEWS, 600, 1), 0.45, 1),
        window(titles(NEWS, 600, 2), 0.47, 2),
        MonitoringConfig(),
    )
    assert report.enough_data
    assert not report.drifted, report.to_markdown()
    names = {c.name for c in report.checks}
    assert {
        "psi_n_chars",
        "psi_p_fake",
        "fake_share_delta",
        "oov_rate_delta",
        "domain_auc",
    } <= names


def test_compare_detects_topic_and_share_drift() -> None:
    report = compare(
        window(titles(NEWS, 600, 1), 0.45, 1),
        window(titles(GOSSIP, 600, 2), 0.15, 2, length_shift=30),
        MonitoringConfig(),
    )
    assert report.drifted
    assert {"domain_auc", "oov_rate_delta", "fake_share_delta", "psi_n_chars"} <= set(
        report.drifted_checks
    )
    assert "DRIFT" in report.to_markdown()
    assert report.to_dict()["drifted"] is True


def test_compare_without_text_skips_text_checks() -> None:
    ref = window(titles(NEWS, 300, 1), 0.45, 1).assign(text=None)
    cur = window(titles(NEWS, 300, 2), 0.45, 2).assign(text=None)
    report = compare(ref, cur, MonitoringConfig())
    assert "domain_auc" not in {c.name for c in report.checks}
    assert any("Raw text" in note for note in report.notes)


def test_small_window_gives_no_verdict() -> None:
    ref = window(titles(NEWS, 50, 1), 0.45, 1)
    report = compare(ref, ref, MonitoringConfig(min_window=200))
    assert not report.enough_data and not report.drifted and report.checks == []
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False))["current_fake_share"] is None


def test_performance_on_labelled_subset() -> None:
    cur = window(titles(NEWS, 300, 2), 0.5, 2)
    cur["true_label"] = None
    cur.loc[:9, "true_label"] = cur.loc[:9, "label"]  # 10 labelled, all correct
    report = compare(window(titles(NEWS, 300, 1), 0.5, 1), cur, MonitoringConfig())
    assert report.performance["current"]["n_labelled"] == 10
    assert report.performance["current"]["accuracy"] == 1.0
    assert "reference" not in report.performance
