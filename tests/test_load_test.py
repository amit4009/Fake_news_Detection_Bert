"""The load-test statistics and report text (the HTTP part needs a running API)."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("load_test", ROOT / "scripts" / "load_test.py")
assert _spec and _spec.loader
load_test = importlib.util.module_from_spec(_spec)
sys.modules["load_test"] = load_test  # dataclasses look the module up by name
_spec.loader.exec_module(load_test)

Sample = load_test.Sample


def test_summarize_counts_successes_only() -> None:
    samples = [Sample(float(ms), 200) for ms in range(1, 101)] + [Sample(5000.0, 503)]
    r = load_test.summarize(users=2, batch=0, duration_s=10.0, samples=samples)
    assert r.requests == 101
    assert r.errors == 1
    assert r.requests_per_s == 10.0  # 100 successes in 10 s
    assert r.titles_per_s == 10.0
    assert r.p50_ms == pytest.approx(50.5)
    assert r.max_ms == 100.0  # the 5 s error is not in the latency figures


def test_batch_throughput_is_in_titles() -> None:
    r = load_test.summarize(1, 16, 4.0, [Sample(100.0, 200)] * 8)
    assert r.requests_per_s == 2.0
    assert r.titles_per_s == 32.0


def test_all_errors_gives_nan_latency() -> None:
    r = load_test.summarize(1, 0, 1.0, [Sample(10.0, 0)])
    assert r.errors == 1
    assert math.isnan(r.p95_ms)


def test_summary_reports_peak_and_target() -> None:
    fast = load_test.summarize(1, 0, 10.0, [Sample(100.0, 200)] * 90)
    slow = load_test.summarize(10, 0, 10.0, [Sample(900.0, 200)] * 100)
    lines = load_test.summary_lines([fast, slow])
    assert "10.0 titles/s, reached at 10 users" in lines[0]
    assert "up to 1 concurrent users" in lines[1]
    assert "Errors: 0 of 190" in lines[-1]
