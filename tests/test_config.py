"""Smoke tests for src.config."""
from pathlib import Path

import pytest

from src.config import get, load_config, model_short

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["llama3-8b", "qwen2-7b", "mistral-7b"])
def test_load_each_config(name):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    assert cfg["model"]["short"] == name
    assert "name" in cfg["model"]
    assert isinstance(cfg["calibration"]["n_samples"], int)
    assert cfg["calibration"]["n_samples"] > 0


def test_dotted_get():
    cfg = load_config(ROOT / "configs" / "llama3-8b.yaml")
    assert get(cfg, "quantize.gptq.bits") == 4
    assert get(cfg, "doesnt.exist", default=42) == 42


def test_model_short_helper():
    cfg = load_config(ROOT / "configs" / "qwen2-7b.yaml")
    assert model_short(cfg) == "qwen2-7b"


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")
