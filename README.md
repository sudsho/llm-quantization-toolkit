# llm-quantization-toolkit

Quantize open-weight LLMs (Llama-3.2, Qwen2.5, Mistral) using GPTQ, AWQ, and
bitsandbytes (8-bit / 4-bit). Serve them via vLLM. Run an eval suite that
measures perplexity on wikitext, plus MMLU / HumanEval / HellaSwag accuracy
through `lm-evaluation-harness`. Capture latency p50/p99, throughput, and
peak GPU memory in a single results matrix.

## Why

Production teams are shipping smaller boxes and longer contexts at the same
time. Quantization is the cheap lever: 4-bit weights drop a 70B model into a
single A100 80G and a 7B into a 24G consumer GPU, with single-digit accuracy
drop on most benchmarks. There are three main flavors (GPTQ, AWQ, BnB) and
each has its own sharp edges. This repo runs all three, on the same models,
through the same eval suite, so the picks are data-driven and not vibes.

## Status

WIP. Initial scaffold.

## Layout

```
configs/        per-model yamls (llama3-8b, qwen2-7b, mistral-7b)
src/quantize/   gptq.py, awq.py, bnb.py wrappers
src/serve/      vllm config builders per quant scheme
src/calibration.py
src/eval.py     lm-eval harness wrapper + perplexity
src/benchmark.py
src/visualize.py
tests/
notebooks/
scripts/
results/
```

## License

MIT.
