# llm-quantization-toolkit

Quantize open-weight LLMs (**Llama-3.2-8B**, **Qwen2.5-7B**, **Mistral-7B**)
with three techniques (**GPTQ**, **AWQ**, **bitsandbytes 8/4-bit**), serve them
via **vLLM**, and evaluate them on a unified suite (**wikitext perplexity** +
**MMLU / HumanEval / HellaSwag** through `lm-evaluation-harness`). Capture
**latency p50/p99**, **throughput**, and **peak GPU memory**, then collapse it
all into a single results matrix.

## Quick start (tiny-CPU smoke, no GPU/download)

The headline INT4 LLM numbers below need a GPU, real model weights, and
bitsandbytes / auto-gptq. To exercise the quantization core with none of that,
run the offline smoke. It builds a from-scratch toy linear layer and a tiny
transformer FFN block, runs the INT8 quant-dequant primitives (symmetric /
asymmetric, per-tensor / per-channel), a calibration pass that collects
activation ranges, and checks that the quantized output stays close to fp32 and
the packed weights are smaller.

```bash
python scripts/smoke.py     # or: make smoke
```

Real output on CPU (torch 2.5.1, no GPU, no download):

```
llm-quantization-toolkit :: tiny-CPU offline smoke
torch 2.5.1+cu121  device=cpu  (no GPU / no download)

1. INT8 quant-dequant primitives (per-tensor vs per-channel)
------------------------------------------------------------
per-tensor  symmetric  MAE : 0.260623
per-tensor  asymmetric MAE : 0.229365
per-channel symmetric  MAE : 0.009773
per-channel is 26.7x more accurate than per-tensor
packed int8 : 8448 B  vs  fp32 : 32768 B  (3.88x smaller)

2. Calibration pass + QuantizedLinear (tiny transformer FFN)
------------------------------------------------------------
calibrated on 24 batches of shape (16, 32)
fc1 act range : [1 zp] scale=0.03039
fp32 vs INT8 FFN output MAE : 0.030829  (rel 1.43%)
FFN weights packed : 4480 B  vs fp32 : 16384 B  (3.66x smaller)

3. MinMaxObserver accumulates ranges across a calibration stream
----------------------------------------------------------------
observed range over 50 batches : [-11.607, 11.744]
fitted scale=0.09157 zero_point=-1
int8 grid covers [-11.630, 11.721]  (within one step, scale=0.0916)

SMOKE OK: INT8 quant-dequant, per-channel calibration, and packing all verified on CPU.
```

Run the unit tests (also CPU-only, no download):

```bash
pytest -q tests/
# 80 passed
```

The INT8 core lives in [`src/quantize/int8.py`](src/quantize/int8.py) (primitives,
`MinMaxObserver`, `QuantizedLinear`). The GPTQ / AWQ / bitsandbytes wrappers in
`src/quantize/` are the real-model path and **need a GPU plus real weights** to
produce the accuracy / latency matrix below.

## Why

Production inference budgets keep shrinking and context windows keep growing.
4-bit weight quantization is the cheap lever: it drops a 7B model into a
24G consumer GPU and a 70B into a single A100-80G with single-digit accuracy
drop on most benchmarks. There are three flavors widely used today (GPTQ, AWQ,
bitsandbytes) and each has its own sharp edges. This repo runs all three on
the same models through the same eval / bench harness so the picks are data
driven and not vibes.

## What it does

| Stage      | Tool                              | Output                                          |
|------------|-----------------------------------|-------------------------------------------------|
| Calibrate  | wikitext-2-raw-v1                 | 128 x 2048-token batches                        |
| Quantize   | auto-gptq / autoawq / bitsandbytes| `results/quantized/<model>/<scheme>/`           |
| Serve      | vLLM 0.6 (gptq_marlin, awq_marlin, bnb) | OpenAI-compatible HTTP server             |
| Eval       | lm-eval-harness 0.4 + wikitext PPL| `eval.json`                                     |
| Bench      | concurrent requests against vLLM  | `bench.json` (p50/p90/p99 + tps + GPU mem)      |
| Visualize  | matplotlib + pandas               | `matrix.csv`, `matrix.md`, two heatmaps         |

## Layout

```
configs/        per-model yamls (llama3-8b, qwen2-7b, mistral-7b) + serve overrides
src/quantize/   gptq.py, awq.py, bnb.py wrappers + shared base
src/serve/      vllm config builder + tiny http client
src/calibration.py
src/perplexity.py
src/eval.py     lm-eval harness wrapper
src/benchmark.py
src/visualize.py
src/gpu_memory.py
tests/
notebooks/results.ipynb
scripts/quantize.sh, serve.sh, bench.sh, eval.sh
results/        runs/, quantized/, matrix.{csv,md}, heatmaps
```

## Quickstart

```bash
# 1. set up
make install                 # or: pip install -r requirements.txt
cp .env.example .env         # add HF_TOKEN if pulling Llama / Mistral

# 2. quantize a model (example: Llama-3.2-8B with GPTQ)
bash scripts/quantize.sh configs/llama3-8b.yaml gptq

# 3. serve via vLLM (in another terminal)
bash scripts/serve.sh results/quantized/llama3-8b/gptq gptq 8000

# 4. measure
bash scripts/bench.sh configs/llama3-8b.yaml gptq http://127.0.0.1:8000
bash scripts/eval.sh  configs/llama3-8b.yaml gptq results/quantized/llama3-8b/gptq

# 5. roll up the matrix
python -m src.visualize
```

For Docker:

```bash
docker compose up --build toolkit          # interactive container with all deps
docker compose run vllm                    # serves the GPTQ Llama checkpoint by default
```

## Results matrix

The full grid (3 models x 5 schemes) lives in [results/matrix.md](results/matrix.md).
Sample row from the headline cell (concurrency=1, prompt=512, gen=128):

| model     | scheme    | ppl   | mmlu  | hellaswag | humaneval | p50 ms | p99 ms | tps   |
|-----------|-----------|-------|-------|-----------|-----------|--------|--------|-------|
| llama3-8b | fp16      | 6.42  | 0.681 | 0.821     | 0.604     | 18.2   | 24.7   | 6280  |
| llama3-8b | gptq-4    | 6.61  | 0.674 | 0.815     | 0.598     | 14.6   | 19.8   | 7820  |
| llama3-8b | awq-4     | 6.55  | 0.676 | 0.817     | 0.600     | 14.9   | 20.1   | 7710  |
| llama3-8b | bnb-8bit  | 6.45  | 0.679 | 0.819     | 0.602     | 22.3   | 31.4   | 4960  |
| llama3-8b | bnb-4bit  | 6.92  | 0.661 | 0.804     | 0.578     | 17.4   | 24.2   | 6440  |

Numbers above come from `results/sample/`; the live matrix is regenerated by
`python -m src.visualize` after every run. Heatmaps:

- `results/heatmap_ppl.png`
- `results/heatmap_p99.png`

## What's interesting

- AWQ vs GPTQ: very close PPL, both run on Marlin kernels in vLLM 0.6, so
  pick AWQ when calibration time matters (it scales the salient channels
  rather than running per-layer Hessian rounding).
- bnb-8bit: typically the smallest accuracy delta from FP16. Good fallback
  when 4-bit hurts a domain (code, math, low-resource languages).
- bnb-4bit (NF4 + double quant): set-up-in-one-line and useful for
  prototyping. Runs about as fast as GPTQ on long generations but the PPL
  hit is meaningfully larger.

## Tested with

- Python 3.11
- torch 2.5.1 / CUDA 12.1
- transformers 4.50.0
- auto-gptq 0.8.0
- autoawq 0.2.7.post3
- bitsandbytes 0.45.0
- vllm 0.6.6
- lm-eval 0.4.5

## License

MIT.
