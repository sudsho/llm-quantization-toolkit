"""Tests for the mixed calibration source mixer."""
from __future__ import annotations

import pytest

from src import calibration_sources


class _FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 32000 for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr((i % 26) + 97) for i in ids)


def _fake_load_dataset(name, subset, split=None):
    n = {"wikitext": 60, "bigcode/the-stack-smol": 30,
         "OpenAssistant/oasst1": 20}.get(name, 20)
    return [{"text": "abcdefgh" * 200} for _ in range(n)]


def test_mixed_split_default_fractions(monkeypatch):
    monkeypatch.setattr("datasets.load_dataset", _fake_load_dataset, raising=False)
    out = calibration_sources.build_mixed_calibration(
        tokenizer=_FakeTok(), n_total=20, seq_len=64, seed=1
    )
    assert len(out) == 20
    for s in out:
        assert len(s.input_ids) == 64


def test_mixed_skips_failing_source(monkeypatch):
    def loader(name, subset, split=None):
        if name == "OpenAssistant/oasst1":
            raise RuntimeError("network")
        return [{"text": "abc" * 500}] * 30

    monkeypatch.setattr("datasets.load_dataset", loader, raising=False)
    out = calibration_sources.build_mixed_calibration(
        tokenizer=_FakeTok(), n_total=10, seq_len=32, seed=1,
    )
    # chat source is skipped; we still get up to 10 from wikitext+code
    assert 1 <= len(out) <= 10
