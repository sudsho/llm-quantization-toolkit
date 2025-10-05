"""Calibration data prep for GPTQ / AWQ.

Both algorithms need a small set of representative input sequences (typically
128 of length 2048) to fit per-channel scales / Hessians. Wikitext is the
default. Helper here takes care of tokenization, length filtering, and
deterministic sampling.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable

from .utils import get_logger

log = get_logger(__name__)


@dataclass
class CalibSample:
    input_ids: list[int]
    text: str


def _filter_long(samples: Iterable[dict], min_chars: int) -> list[dict]:
    return [s for s in samples if len(s.get("text", "")) >= min_chars]


def build_calibration(
    tokenizer: Any,
    n_samples: int,
    seq_len: int,
    dataset_name: str = "wikitext",
    subset: str = "wikitext-2-raw-v1",
    split: str = "train",
    seed: int = 1729,
    min_chars: int = 256,
) -> list[CalibSample]:
    """Build N samples of length seq_len from a HF dataset.

    Returns a list of CalibSample. Each `input_ids` is exactly `seq_len` tokens
    long. We sample documents, concatenate, then chunk; this avoids the bias
    you get from picking only long documents.
    """
    from datasets import load_dataset  # lazy import: heavy

    ds = load_dataset(dataset_name, subset, split=split)
    docs = _filter_long(ds, min_chars=min_chars)
    if not docs:
        raise RuntimeError(f"no docs >= {min_chars} chars in {dataset_name}/{subset}")

    rng = random.Random(seed)
    rng.shuffle(docs)

    out: list[CalibSample] = []
    buf_ids: list[int] = []
    buf_txt: list[str] = []
    for d in docs:
        text = d["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        buf_ids.extend(ids)
        buf_txt.append(text)
        while len(buf_ids) >= seq_len and len(out) < n_samples:
            chunk_ids = buf_ids[:seq_len]
            buf_ids = buf_ids[seq_len:]
            chunk_txt = tokenizer.decode(chunk_ids, skip_special_tokens=True)
            out.append(CalibSample(input_ids=chunk_ids, text=chunk_txt))
        if len(out) >= n_samples:
            break

    if len(out) < n_samples:
        log.warning("only got %d / %d calibration samples", len(out), n_samples)
    return out


def to_gptq_examples(samples: list[CalibSample]) -> list[dict]:
    """auto-gptq quantizer expects [{"input_ids": tensor, "attention_mask": tensor}]."""
    import torch

    out = []
    for s in samples:
        ids = torch.tensor([s.input_ids], dtype=torch.long)
        mask = torch.ones_like(ids)
        out.append({"input_ids": ids, "attention_mask": mask})
    return out


def to_awq_examples(samples: list[CalibSample]) -> list[str]:
    """autoawq's `quant_config` accepts a list of strings."""
    return [s.text for s in samples]
