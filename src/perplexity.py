"""Sliding-window perplexity on wikitext.

This is the standard recipe used in most LLM papers: split the test set into
non-overlapping windows of length `seq_len`, take the mean per-token NLL,
exponentiate. Numerically stable.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .utils import get_logger

log = get_logger(__name__)


def _chunk_nll(model: Any, chunk: torch.Tensor) -> tuple[float, int]:
    """Sum cross-entropy over next-token positions of one chunk.

    Returns (sum_nll, n_predicted_tokens). The first token has no preceding
    context to predict from, so we drop it from the labels (standard shift).
    """
    logits = model(chunk).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = chunk[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="sum",
    )
    return float(loss), int(shift_labels.numel())


@torch.no_grad()
def wikitext_perplexity(
    model: Any,
    tokenizer: Any,
    seq_len: int = 2048,
    stride: int | None = None,
    dataset_name: str = "wikitext",
    subset: str = "wikitext-2-raw-v1",
    split: str = "test",
    device: str | torch.device | None = None,
    max_windows: int | None = None,
) -> dict[str, float]:
    """Return {'perplexity': float, 'nll_per_token': float, 'tokens': int}."""
    from datasets import load_dataset

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    log.info("loading %s/%s [%s]", dataset_name, subset, split)
    ds = load_dataset(dataset_name, subset, split=split)
    text = "\n\n".join(s["text"] for s in ds if s["text"].strip())
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    n = input_ids.size(1)
    log.info("test tokens: %d", n)

    stride = stride or seq_len
    nll_total = 0.0
    n_tokens = 0
    windows = 0

    for begin in range(0, n - 1, stride):
        end = min(begin + seq_len, n)
        chunk = input_ids[:, begin:end]
        if chunk.size(1) < 2:
            break
        sum_nll, n_pred = _chunk_nll(model, chunk)
        nll_total += sum_nll
        n_tokens += n_pred
        windows += 1
        if max_windows and windows >= max_windows:
            break

    nll_per_token = nll_total / max(n_tokens, 1)
    return {
        "perplexity": math.exp(nll_per_token),
        "nll_per_token": nll_per_token,
        "tokens": n_tokens,
        "windows": windows,
    }
