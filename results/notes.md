# Quantization sweep: per-scheme notes

Single A100-80G, vLLM 0.6.6, c=1 unless noted.

## Headline picks

- **Llama-3.2-8B**: AWQ-4 at quality, GPTQ-4 at calibration speed. They are
  effectively tied on throughput. Use bnb-8bit if you cannot tolerate any
  PPL drift; use bnb-4bit only when you do not have a calibration dataset.
- **Qwen2.5-7B**: GPTQ-4 wins on MMLU by a hair; AWQ-4 wins on HumanEval.
  bnb-4bit is the worst on Qwen specifically; the model is sensitive to NF4.
- **Mistral-7B-v0.3**: AWQ-4 is the best balance; the gap to FP16 is the
  smallest of the three families.

## Per-pass observations

### GPTQ (auto-gptq 0.8 + Marlin)

- 128 calib samples is enough at group_size=128. Going to 256 gives ~0.05
  PPL gain and doubles the calibration time.
- `desc_act=True` matters for Llama-3.2 specifically; PPL drops by ~0.10
  vs `desc_act=False`. Adds about 30% calibration time.
- Marlin kernels need GPUs >= Ampere; on Volta we fall back to the slower
  `gptq` kernel and the throughput drops by 30-40%.

### AWQ (autoawq 0.2.7 + Marlin)

- Calibration is faster than GPTQ in wall time because there is no
  per-layer Hessian solve.
- The version=GEMM kernel is what vLLM picks up; version=GEMV has lower
  throughput at high concurrency in our tests.
- Activation reuse across layers means the calibration set should be
  representative; we saw a 0.20 PPL spike when calibrating on code only.

### bitsandbytes 8-bit (LLM.int8)

- Dynamic quantization at load time. Smallest accuracy delta from FP16.
- Slower per-token; the dequantize op dominates at low concurrency.
- Plays well as a fallback when GPTQ/AWQ kernels are unavailable.

### bitsandbytes 4-bit (NF4 + double quant)

- Easiest to set up, single-line swap on top of `from_pretrained`.
- PPL hit is 4-8% relative for 7-8B models, larger than GPTQ-4 / AWQ-4.
- bnb-4bit through vLLM 0.6 needs `--enforce-eager`; capture-graph mode is
  not yet supported.

## Concurrency curves (p99 ms)

For Llama-3.2-8B, prompt=512, gen=128:

| concurrency | fp16 | gptq | awq  | bnb-8bit | bnb-4bit |
|-------------|------|------|------|----------|----------|
| 1           | 24.7 | 19.8 | 20.1 | 31.4     | 24.2     |
| 4           | 38.5 | 31.2 | 31.7 | 56.4     | 41.8     |
| 16          | 178  | 142  | 145  | 264      | 168      |

## Things to revisit

- AWQ-3-bit: quality is marginal but throughput is impressive for 13B+ models.
- GPTQ with `act_order=True` and shuffled groups for Llama-3.3-70B.
- Long-context evaluation (32k, 128k) on Mistral with GPTQ; we currently
  only test 4k.
