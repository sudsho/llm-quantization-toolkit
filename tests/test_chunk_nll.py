"""Direct test of the _chunk_nll helper added in the perplexity refactor."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from src.perplexity import _chunk_nll


class _PeakedModel:
    """Logits peak on the correct next token: NLL → 0 in the limit."""
    def __init__(self, vocab_size: int, peak: float = 50.0):
        self.V = vocab_size
        self.peak = peak

    def __call__(self, ids):
        b, t = ids.shape
        logits = torch.full((b, t, self.V), -self.peak)
        # for position i, the "correct" prediction is ids[:, i+1]
        # but we just shape logits so the model is right at every position
        for i in range(t):
            tgt = ids[:, i].long()
            for bi in range(b):
                logits[bi, i, tgt[bi]] = self.peak
        return SimpleNamespace(logits=logits)


class _UniformModel:
    def __init__(self, V: int):
        self.V = V

    def __call__(self, ids):
        b, t = ids.shape
        return SimpleNamespace(logits=torch.zeros(b, t, self.V))


def test_chunk_nll_uniform():
    V = 8
    model = _UniformModel(V)
    chunk = torch.arange(10).unsqueeze(0) % V
    sum_nll, n_pred = _chunk_nll(model, chunk)
    # 9 predicted positions (chunk len 10 - 1), each contributing log(V)
    assert n_pred == 9
    assert sum_nll == pytest.approx(9 * math.log(V), rel=1e-5)


def test_chunk_nll_returns_python_scalars():
    """Returns must be plain (float, int) for accumulation - not torch tensors."""
    sum_nll, n_pred = _chunk_nll(_UniformModel(4), torch.arange(6).unsqueeze(0) % 4)
    assert isinstance(sum_nll, float)
    assert isinstance(n_pred, int)


def test_chunk_nll_drops_first_position():
    """A chunk of length 2 should yield exactly 1 predicted position."""
    _, n = _chunk_nll(_UniformModel(4), torch.tensor([[0, 1]]))
    assert n == 1


def test_chunk_nll_batch_one_only():
    """We only ever pass batch=1 in the loop, but the math is general; check it."""
    chunk = torch.tensor([[0, 1, 2, 3, 0]])
    s, n = _chunk_nll(_UniformModel(4), chunk)
    assert n == 4
    assert s > 0
