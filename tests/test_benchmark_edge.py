"""Edge cases for benchmark math: degenerate inputs, monotonicity, fractional p."""
from __future__ import annotations

import pytest

from src import benchmark


def test_percentile_two_points():
    # interpolation between two points
    assert benchmark._percentile([10.0, 20.0], 50) == pytest.approx(15.0)
    assert benchmark._percentile([10.0, 20.0], 0) == 10.0
    assert benchmark._percentile([10.0, 20.0], 100) == 20.0


def test_percentile_unsorted_input():
    """The fn must sort internally; order of input shouldn't matter."""
    a = benchmark._percentile([50, 10, 30, 20, 40], 50)
    b = benchmark._percentile([10, 20, 30, 40, 50], 50)
    assert a == b == pytest.approx(30.0)


def test_percentile_monotonic_in_p():
    vals = [1.0, 2.0, 5.0, 9.0, 11.0, 14.0, 19.0]
    last = float("-inf")
    for p in [0, 10, 25, 50, 75, 90, 95, 99, 100]:
        v = benchmark._percentile(vals, p)
        assert v >= last
        last = v


def test_percentile_fractional_p():
    # interpolation should be continuous
    vals = [0.0, 100.0]
    # p=50 → 50, p=25 → 25, p=75 → 75
    assert benchmark._percentile(vals, 25) == pytest.approx(25.0)
    assert benchmark._percentile(vals, 75) == pytest.approx(75.0)


def test_percentile_repeated_values():
    vals = [5.0] * 10
    for p in [0, 25, 50, 75, 99, 100]:
        assert benchmark._percentile(vals, p) == 5.0


def test_make_prompt_truncates_when_short():
    """If prompt_len < base len, decode should still hit the target length."""
    class Tok:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

        def decode(self, ids, skip_special_tokens=False):
            return "y" * len(ids)

    p = benchmark._make_prompt(Tok(), prompt_len=10)
    assert len(p) == 10


def test_bench_point_defaults():
    pt = benchmark.BenchPoint(prompt_len=1, gen_len=1, concurrency=1, n_iters=1)
    assert pt.errors == 0
    assert pt.throughput_tok_per_s == 0.0
    assert pt.latency_ms == {}
