"""Calibration sampler tests using a fake tokenizer + datasets monkeypatch."""
from __future__ import annotations

from typing import Any

import pytest

from src import calibration


class FakeTok:
    """Char-per-token fake tokenizer."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 32000 for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr((i % 26) + 97) for i in ids)


def _fake_load_dataset(*args, **kwargs):
    # produces a list-like object with a .__iter__ over dicts with "text"
    docs = [{"text": "abcdefgh" * 200} for _ in range(40)]
    return docs


def test_build_calibration_returns_n_samples(monkeypatch):
    monkeypatch.setattr("datasets.load_dataset", _fake_load_dataset, raising=False)
    # patch the import inside the function
    import datasets  # noqa: F401

    samples = calibration.build_calibration(
        tokenizer=FakeTok(),
        n_samples=5,
        seq_len=128,
        seed=42,
        min_chars=10,
    )
    assert len(samples) == 5
    for s in samples:
        assert len(s.input_ids) == 128
        assert isinstance(s.text, str)


def test_to_awq_examples_returns_strings(monkeypatch):
    monkeypatch.setattr("datasets.load_dataset", _fake_load_dataset, raising=False)
    samples = calibration.build_calibration(
        tokenizer=FakeTok(), n_samples=3, seq_len=64, seed=1, min_chars=10
    )
    out = calibration.to_awq_examples(samples)
    assert all(isinstance(t, str) for t in out)
    assert len(out) == 3


def test_zero_samples_when_docs_too_short(monkeypatch):
    monkeypatch.setattr(
        "datasets.load_dataset",
        lambda *a, **k: [{"text": "abc"}],
        raising=False,
    )
    with pytest.raises(RuntimeError):
        calibration.build_calibration(
            tokenizer=FakeTok(), n_samples=2, seq_len=64, min_chars=512
        )
