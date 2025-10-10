"""Latency / throughput / memory benchmark against a running vLLM server."""
from __future__ import annotations

import argparse
import statistics as stats
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import load_config, model_short
from .serve.vllm_client import complete, health
from .utils import dump_json, get_logger, run_dir

log = get_logger(__name__)


@dataclass
class BenchPoint:
    prompt_len: int
    gen_len: int
    concurrency: int
    n_iters: int
    latency_ms: dict[str, float] = field(default_factory=dict)  # p50/p90/p99/mean
    throughput_tok_per_s: float = 0.0
    errors: int = 0


def _make_prompt(tokenizer: Any, prompt_len: int) -> str:
    """Build a prompt that tokenizes to roughly `prompt_len` tokens."""
    base = "The history of computing in five paragraphs. " * 200
    ids = tokenizer.encode(base, add_special_tokens=False)[:prompt_len]
    return tokenizer.decode(ids, skip_special_tokens=True)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def run_point(
    base_url: str,
    model: str,
    prompt: str,
    gen_len: int,
    concurrency: int,
    n_iters: int,
) -> BenchPoint:
    latencies: list[float] = []
    completion_tokens: list[int] = []
    errors = [0]
    lock = threading.Lock()

    def worker():
        try:
            r = complete(base_url, model, prompt, max_tokens=gen_len, temperature=0.0)
            with lock:
                latencies.append(r.elapsed_sec * 1000.0)
                completion_tokens.append(r.completion_tokens)
        except Exception:  # noqa: BLE001
            with lock:
                errors[0] += 1

    t0 = time.perf_counter()
    for _ in range(n_iters):
        threads = [threading.Thread(target=worker) for _ in range(concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    wall = time.perf_counter() - t0

    total_tokens = sum(completion_tokens)
    pt = BenchPoint(
        prompt_len=0,  # filled in by caller
        gen_len=gen_len,
        concurrency=concurrency,
        n_iters=n_iters,
        latency_ms={
            "mean": stats.mean(latencies) if latencies else 0.0,
            "p50": _percentile(latencies, 50),
            "p90": _percentile(latencies, 90),
            "p99": _percentile(latencies, 99),
        },
        throughput_tok_per_s=(total_tokens / wall) if wall > 0 else 0.0,
        errors=errors[0],
    )
    return pt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser("vllm-bench")
    p.add_argument("--config", required=True)
    p.add_argument("--scheme", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--served-name", default=None,
                   help="--served-model-name from vllm; defaults to model.short")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    short = model_short(cfg)
    served = args.served_name or short

    if not health(args.base_url):
        log.error("vllm health check failed at %s", args.base_url)
        return 2

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], use_fast=True)

    bcfg = cfg["benchmark"]
    out = Path(args.out) if args.out else run_dir(short, args.scheme)

    points: list[dict[str, Any]] = []
    for plen in bcfg["prompt_lens"]:
        prompt = _make_prompt(tok, plen)
        for glen in bcfg["gen_lens"]:
            for c in bcfg["concurrencies"]:
                # warmup
                for _ in range(int(bcfg["warmup"])):
                    try:
                        complete(args.base_url, served, prompt, max_tokens=8, temperature=0.0)
                    except Exception:  # noqa: BLE001
                        pass
                pt = run_point(
                    args.base_url, served, prompt, glen, c, int(bcfg["iters"])
                )
                pt.prompt_len = plen
                points.append(asdict(pt))
                log.info("p=%d g=%d c=%d -> p50=%.1fms p99=%.1fms tput=%.1ftps errs=%d",
                         plen, glen, c, pt.latency_ms["p50"], pt.latency_ms["p99"],
                         pt.throughput_tok_per_s, pt.errors)

    summary = {
        "model_short": short,
        "scheme": args.scheme,
        "base_url": args.base_url,
        "served_name": served,
        "points": points,
    }
    dump_json(summary, out / "bench.json")
    log.info("wrote %s", out / "bench.json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
