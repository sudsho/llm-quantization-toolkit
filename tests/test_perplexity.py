"""Sliding-window perplexity: math-only tests with a tiny stub model.

We don't load wikitext or a real model here. Instead we monkey-patch
`load_dataset` and pass a fake model+tokenizer that emits known logits, so we
can check that nll_per_token aggregates correctly across windows and that the
exp() at the end produces the expected ppl.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from src import perplexity


class FakeTokenizer:
    """Encodes by char-index and returns a fixed-length tensor."""
    def __init__(self, n_tokens: int, vocab_size: int = 32):
        self.n = n_tokens
        self.vocab_size = vocab_size

    def __call__(self, text, return_tensors="pt"):
        ids = torch.arange(self.n).unsqueeze(0) % self.vocab_size
        return SimpleNamespace(input_ids=ids)


class UniformModel:
    """Always emits uniform logits over `vocab_size`. NLL per token = log(V)."""
    def __init__(self, vocab_size: int):
        self.V = vocab_size

    def __call__(self, ids):
        b, t = ids.shape
        logits = torch.zeros(b, t, self.V)
        return SimpleNamespace(logits=logits)


def _patch_load_dataset(monkeypatch, n_chars: int = 1000):
    # the fn call signature is load_dataset(name, subset, split=...) → list of {"text": ...}
    def fake(*a, **kw):
        return [{"text": "x" * n_chars}]
    monkeypatch.setattr("datasets.load_dataset", fake, raising=False)
    # also patch the bound import inside perplexity if it has one
    import datasets as _d
    monkeypatch.setattr(_d, "load_dataset", fake)


def test_uniform_model_gives_log_vocab(monkeypatch):
    V = 16
    n = 64
    _patch_load_dataset(monkeypatch)
    tok = FakeTokenizer(n, vocab_size=V)
    model = UniformModel(V)

    out = perplexity.wikitext_perplexity(
        model, tok, seq_len=32, stride=32, device="cpu", max_windows=2
    )
    # uniform logits → cross_entropy = log(V) per token
    assert out["nll_per_token"] == pytest.approx(math.log(V), rel=1e-5)
    assert out["perplexity"] == pytest.approx(V, rel=1e-5)
    assert out["windows"] == 2


def test_short_chunk_breaks_loop(monkeypatch):
    V = 8
    _patch_load_dataset(monkeypatch)
    tok = FakeTokenizer(1, vocab_size=V)  # only 1 token total → loop should break
    model = UniformModel(V)

    out = perplexity.wikitext_perplexity(
        model, tok, seq_len=32, stride=32, device="cpu"
    )
    # no windows ran
    assert out["windows"] == 0
    assert out["tokens"] == 0
    # perplexity = exp(0/1) = 1 (the divide-by-zero guard returns 0 nll)
    assert out["perplexity"] == pytest.approx(1.0)


def test_max_windows_cap(monkeypatch):
    V = 4
    _patch_load_dataset(monkeypatch)
    tok = FakeTokenizer(1024, vocab_size=V)
    model = UniformModel(V)

    out = perplexity.wikitext_perplexity(
        model, tok, seq_len=64, stride=64, device="cpu", max_windows=3
    )
    assert out["windows"] == 3
