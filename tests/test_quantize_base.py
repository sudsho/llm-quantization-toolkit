"""Tests for the quantizer factory and the QuantizationResult dataclass."""
from __future__ import annotations

import pytest

from src.quantize import base


def test_get_quantizer_unknown_scheme():
    with pytest.raises(ValueError, match="unknown scheme"):
        base.get_quantizer("xyz")


def test_get_quantizer_normalises_case():
    """Case shouldn't matter; lazy-import may fail, but the dispatch lookup
    itself shouldn't fall through to the ValueError branch."""
    for s in ["GPTQ", "Awq", "BNB-8bit"]:
        try:
            base.get_quantizer(s)
        except ValueError:
            pytest.fail(f"scheme {s!r} should be recognised")
        except ImportError:
            # heavy deps may be missing in CI; that's fine - dispatch worked
            pass


def test_quantization_result_to_dict_round_trip():
    r = base.QuantizationResult(
        scheme="gptq",
        model_short="llama3-8b",
        out_dir="/tmp/x",
        bits=4,
        group_size=128,
        elapsed_sec=42.0,
        peak_gpu_mem_bytes=10_000_000_000,
        notes="ok",
        extra={"calib_samples": 128},
    )
    d = r.to_dict()
    assert d["scheme"] == "gptq"
    assert d["bits"] == 4
    assert d["extra"]["calib_samples"] == 128
    assert d["peak_gpu_mem_bytes"] == 10_000_000_000


def test_quantization_result_optional_fields():
    r = base.QuantizationResult(
        scheme="bnb-4bit",
        model_short="qwen2-7b",
        out_dir="/tmp/y",
        bits=4,
        group_size=None,
        elapsed_sec=0.0,
    )
    d = r.to_dict()
    assert d["group_size"] is None
    assert d["peak_gpu_mem_bytes"] is None
    assert d["notes"] == ""
    assert d["extra"] == {}


@pytest.mark.parametrize("alias", ["bnb", "bnb-8bit", "bnb-4bit"])
def test_bnb_aliases_dispatch(alias):
    try:
        q = base.get_quantizer(alias)
        assert q is not None
    except ImportError:
        pass
