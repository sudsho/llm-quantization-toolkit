"""Benchmark unit tests: percentiles, prompt builder, json shape.

The HTTP path against vLLM is integration-only (lives behind a `--server`
fixture). Here we test the pure-python parts.
"""
from __future__ import annotations

import math

import pytest

from src import benchmark


def test_percentile_basic():
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert benchmark._percentile(vals, 50) == pytest.approx(30.0)
    # p99 of 5 evenly spaced points
    assert benchmark._percentile(vals, 99) == pytest.approx(49.6)
    # p0 = min
    assert benchmark._percentile(vals, 0) == 10.0
    # p100 = max
    assert benchmark._percentile(vals, 100) == 50.0


def test_percentile_singleton():
    assert benchmark._percentile([7.0], 50) == 7.0


def test_percentile_empty():
    assert benchmark._percentile([], 99) == 0.0


class _FakeTok:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))[:4096]

    def decode(self, ids, skip_special_tokens=False):
        return "x" * len(ids)


def test_make_prompt_target_length():
    tok = _FakeTok()
    prompt = benchmark._make_prompt(tok, prompt_len=64)
    assert len(prompt) == 64
    assert all(c == "x" for c in prompt)


def test_bench_point_dataclass_roundtrip():
    pt = benchmark.BenchPoint(
        prompt_len=128, gen_len=64, concurrency=4, n_iters=10,
        latency_ms={"p50": 12.0, "p99": 30.0, "mean": 13.5, "p90": 18.0},
        throughput_tok_per_s=420.0,
    )
    from dataclasses import asdict
    d = asdict(pt)
    assert d["throughput_tok_per_s"] == 420.0
    assert d["latency_ms"]["p99"] == 30.0
    assert math.isfinite(d["latency_ms"]["mean"])
