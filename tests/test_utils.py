"""Tests for src.utils: logger init, run_dir layout, json round-trip."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from src import utils


def test_logger_singleton():
    a = utils.get_logger("qtk-test")
    b = utils.get_logger("qtk-test")
    assert a is b
    # second call should not double-attach a handler
    assert len(a.handlers) == 1


def test_logger_level_default():
    log = utils.get_logger("qtk-level")
    assert log.level == logging.INFO


def test_run_dir_layout(tmp_path, monkeypatch):
    # redirect RESULTS to tmp
    monkeypatch.setattr(utils, "RESULTS", tmp_path)
    p = utils.run_dir("llama3-8b", "gptq")
    assert p.exists()
    assert p.is_dir()
    parts = p.relative_to(tmp_path).parts
    # runs / model / scheme / stamp
    assert parts[0] == "runs"
    assert parts[1] == "llama3-8b"
    assert parts[2] == "gptq"
    # stamp pattern: 8 digits + T + 6 digits + Z
    stamp = parts[3]
    assert len(stamp) == 16
    assert stamp[8] == "T"
    assert stamp.endswith("Z")


def test_run_dir_unique_per_call(tmp_path, monkeypatch):
    """Two calls in the same second can collide; we only require both directories
    exist (the stamp is at second-resolution, real callers use unique schemes)."""
    monkeypatch.setattr(utils, "RESULTS", tmp_path)
    p1 = utils.run_dir("m", "s1")
    p2 = utils.run_dir("m", "s2")
    assert p1.parent != p2.parent  # scheme differs
    assert p1.exists() and p2.exists()


def test_dump_json_creates_parents(tmp_path):
    target = tmp_path / "deep" / "nested" / "out.json"
    obj = {"a": 1, "b": [1, 2, 3], "c": {"k": "v"}}
    utils.dump_json(obj, target)
    assert target.exists()
    with target.open() as f:
        loaded = json.load(f)
    assert loaded == obj


def test_load_json_round_trip(tmp_path):
    p = tmp_path / "x.json"
    obj = {"x": 3.14, "y": [True, False, None]}
    utils.dump_json(obj, p)
    assert utils.load_json(p) == obj


def test_dump_json_sorted_keys(tmp_path):
    """sort_keys=True is part of the dump contract (stable diffs across runs)."""
    p = tmp_path / "s.json"
    utils.dump_json({"z": 1, "a": 2, "m": 3}, p)
    text = p.read_text()
    # keys should appear in sorted order
    assert text.index('"a"') < text.index('"m"') < text.index('"z"')
