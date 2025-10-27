"""Aggregate eval + bench JSONs into a single results matrix.

Outputs:
  - results/matrix.csv         flat table
  - results/matrix.md          markdown table for the README
  - results/heatmap_ppl.png    PPL heatmap (model x scheme)
  - results/heatmap_p99.png    p99 latency heatmap
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .utils import RESULTS, get_logger, load_json

log = get_logger(__name__)

SCHEMES = ["fp16", "gptq", "awq", "bnb-8bit", "bnb-4bit"]

# headline metric key per lm-eval task (the harness has changed these names
# across versions; we just probe for the first one that exists)
_HEADLINE_KEYS = ("acc,none", "acc_norm,none", "pass@1,none", "acc")
_HEADLINE_TASKS = ("mmlu", "hellaswag", "humaneval")


def _headline_metric(task_results: dict[str, Any]) -> float | None:
    for k in _HEADLINE_KEYS:
        if k in task_results:
            return task_results[k]
    return None


def _bench_headline_row(bench: dict[str, Any]) -> dict[str, float] | None:
    """Return the c=1, p=512, g=128 point as a flat row, or None if absent."""
    for pt in bench.get("points", []):
        if pt["concurrency"] == 1 and pt["prompt_len"] == 512 and pt["gen_len"] == 128:
            return {
                "lat_p50_ms": pt["latency_ms"]["p50"],
                "lat_p99_ms": pt["latency_ms"]["p99"],
                "throughput_tps": pt["throughput_tok_per_s"],
            }
    return None


def collect_runs(root: Path | None = None) -> list[dict[str, Any]]:
    """Walk results/runs/<model>/<scheme>/<stamp>/ and merge eval+bench."""
    root = root or (RESULTS / "runs")
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir():
            continue
        for scheme_dir in sorted(model_dir.iterdir()):
            if not scheme_dir.is_dir():
                continue
            stamps = sorted(scheme_dir.iterdir())
            if not stamps:
                continue
            stamp = stamps[-1]  # latest
            ev = stamp / "eval.json"
            bn = stamp / "bench.json"
            row: dict[str, Any] = {
                "model": model_dir.name,
                "scheme": scheme_dir.name,
                "stamp": stamp.name,
            }
            if ev.exists():
                d = load_json(ev)
                row["perplexity"] = (d.get("perplexity") or {}).get("perplexity")
                lme = (d.get("lm_eval") or {}).get("results") or {}
                for task in _HEADLINE_TASKS:
                    if task in lme:
                        v = _headline_metric(lme[task])
                        if v is not None:
                            row[task] = v
            if bn.exists():
                head = _bench_headline_row(load_json(bn))
                if head is not None:
                    row.update(head)
            rows.append(row)
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    keys = sorted({k for r in rows for k in r.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_md(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    headers = ["model", "scheme", "perplexity", "mmlu", "hellaswag", "humaneval",
               "lat_p50_ms", "lat_p99_ms", "throughput_tps"]
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        cells = []
        for k in headers:
            v = r.get(k, "")
            if isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def make_heatmap(rows: list[dict[str, Any]], metric: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    models = sorted({r["model"] for r in rows})
    schemes = SCHEMES
    grid = np.full((len(models), len(schemes)), np.nan)
    for r in rows:
        if r.get(metric) is None:
            continue
        i = models.index(r["model"])
        if r["scheme"] not in schemes:
            continue
        j = schemes.index(r["scheme"])
        grid[i, j] = float(r[metric])

    fig, ax = plt.subplots(figsize=(1.5 + 1.2 * len(schemes), 1.2 + 0.8 * len(models)))
    im = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(schemes)))
    ax.set_xticklabels(schemes, rotation=30, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_title(metric)
    for i in range(len(models)):
        for j in range(len(schemes)):
            v = grid[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > np.nanmean(grid) else "black", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("visualize")
    p.add_argument("--out-dir", default=str(RESULTS))
    args = p.parse_args(argv)

    out_root = Path(args.out_dir)
    rows = collect_runs()
    if not rows:
        log.warning("no runs found under %s", RESULTS / "runs")
    write_csv(rows, out_root / "matrix.csv")
    write_md(rows, out_root / "matrix.md")
    make_heatmap(rows, "perplexity", out_root / "heatmap_ppl.png")
    make_heatmap(rows, "lat_p99_ms", out_root / "heatmap_p99.png")
    log.info("wrote matrix and heatmaps under %s", out_root)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
