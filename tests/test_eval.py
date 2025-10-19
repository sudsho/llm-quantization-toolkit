"""Tests for src.eval CLI parsing and pure-python paths.

The actual lm-eval / model loading is heavy; we only check the wiring.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src import eval as ev


def test_argparse_required_fields():
    with pytest.raises(SystemExit):
        ev.parse_args([])  # missing args
    args = ev.parse_args([
        "--config", "configs/llama3-8b.yaml",
        "--scheme", "gptq",
        "--model-path", "results/quantized/llama3-8b/gptq",
        "--ppl-only",
    ])
    assert args.scheme == "gptq"
    assert args.ppl_only is True


def test_argparse_scheme_validation():
    with pytest.raises(SystemExit):
        ev.parse_args([
            "--config", "x.yaml", "--scheme", "int3", "--model-path", "p"
        ])


def test_run_lm_eval_calls_simple_evaluate():
    fake_simple = MagicMock(return_value={"results": {"mmlu": {"acc,none": 0.7}}})
    fake_hflm = MagicMock(return_value="lm_obj")
    with patch.dict("sys.modules", {
        "lm_eval": MagicMock(simple_evaluate=fake_simple),
        "lm_eval.models.huggingface": MagicMock(HFLM=fake_hflm),
    }):
        out = ev.run_lm_eval(
            "fake/model",
            tasks=["mmlu"],
            num_fewshot={"mmlu": 5},
            limit=2,
        )
    assert out["results"]["mmlu"]["acc,none"] == 0.7
    fake_simple.assert_called_once()
