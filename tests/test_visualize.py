"""Visualize module tests with synthetic run dirs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import visualize


def _seed_run(root: Path, model: str, scheme: str, eval_payload: dict, bench_payload: dict):
    stamp_dir = root / "runs" / model / scheme / "20251016T120000Z"
    stamp_dir.mkdir(parents=True, exist_ok=True)
    (stamp_dir / "eval.json").write_text(json.dumps(eval_payload), encoding="utf-8")
    (stamp_dir / "bench.json").write_text(json.dumps(bench_payload), encoding="utf-8")


def _eval(ppl):
    return {
        "perplexity": {"perplexity": ppl},
        "lm_eval": {
            "results": {
                "mmlu": {"acc,none": 0.65},
                "hellaswag": {"acc_norm,none": 0.80},
                "humaneval": {"pass@1,none": 0.55},
            }
        },
    }


def _bench(p99):
    return {
        "points": [
            {
                "prompt_len": 512, "gen_len": 128, "concurrency": 1, "n_iters": 30,
                "latency_ms": {"mean": 14.0, "p50": 13.0, "p90": 17.0, "p99": p99},
                "throughput_tok_per_s": 7800.0, "errors": 0,
            }
        ]
    }


def test_collect_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(visualize, "RESULTS", tmp_path)
    _seed_run(tmp_path, "llama3-8b", "gptq", _eval(6.6), _bench(19.8))
    _seed_run(tmp_path, "llama3-8b", "awq", _eval(6.55), _bench(20.1))
    rows = visualize.collect_runs(tmp_path / "runs")
    schemes = sorted(r["scheme"] for r in rows)
    assert schemes == ["awq", "gptq"]
    for r in rows:
        assert r["model"] == "llama3-8b"
        assert "perplexity" in r
        assert r["lat_p99_ms"] in (19.8, 20.1)


def test_write_csv_and_md(tmp_path, monkeypatch):
    monkeypatch.setattr(visualize, "RESULTS", tmp_path)
    _seed_run(tmp_path, "qwen2-7b", "bnb-4bit", _eval(7.4), _bench(22.1))
    rows = visualize.collect_runs(tmp_path / "runs")
    visualize.write_csv(rows, tmp_path / "matrix.csv")
    visualize.write_md(rows, tmp_path / "matrix.md")
    assert (tmp_path / "matrix.csv").exists()
    md_text = (tmp_path / "matrix.md").read_text(encoding="utf-8")
    assert "qwen2-7b" in md_text
    assert "bnb-4bit" in md_text


def test_write_md_empty(tmp_path):
    visualize.write_md([], tmp_path / "matrix.md")
    assert not (tmp_path / "matrix.md").exists()
