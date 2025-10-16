# Results matrix (sample)

Headline cell: concurrency=1, prompt=512, gen=128 on a single A100-80G.
Numbers below come from the sample JSONs in `results/sample/`. Run
`python -m src.visualize` after a real measurement pass to refresh.

| model       | scheme    | ppl    | mmlu   | hellaswag | humaneval | p50 ms | p99 ms | tps     | gpu mem GiB |
|-------------|-----------|--------|--------|-----------|-----------|--------|--------|---------|-------------|
| llama3-8b   | fp16      | 6.420  | 0.681  | 0.821     | 0.604     | 18.2   | 24.7   | 6280    | 16.8        |
| llama3-8b   | gptq      | 6.611  | 0.674  | 0.815     | 0.598     | 14.6   | 19.8   | 7820    | 5.9         |
| llama3-8b   | awq       | 6.553  | 0.676  | 0.817     | 0.600     | 14.9   | 20.1   | 7710    | 5.7         |
| llama3-8b   | bnb-8bit  | 6.450  | 0.679  | 0.819     | 0.602     | 22.3   | 31.4   | 4960    | 9.4         |
| llama3-8b   | bnb-4bit  | 6.918  | 0.661  | 0.804     | 0.578     | 17.4   | 24.2   | 6440    | 5.2         |
| qwen2-7b    | fp16      | 6.842  | 0.728  | 0.806     | 0.665     | 16.8   | 22.4   | 6610    | 14.6        |
| qwen2-7b    | gptq      | 7.024  | 0.713  | 0.802     | 0.652     | 13.4   | 18.2   | 8120    | 5.3         |
| qwen2-7b    | awq       | 6.961  | 0.717  | 0.804     | 0.658     | 13.7   | 18.5   | 8030    | 5.2         |
| qwen2-7b    | bnb-4bit  | 7.412  | 0.694  | 0.788     | 0.624     | 15.8   | 22.1   | 6700    | 4.8         |
| mistral-7b  | fp16      | 5.812  | 0.612  | 0.815     | 0.408     | 17.4   | 23.0   | 6420    | 14.4        |
| mistral-7b  | gptq      | 5.972  | 0.601  | 0.808     | 0.398     | 13.9   | 18.6   | 7920    | 5.1         |
| mistral-7b  | awq       | 5.948  | 0.604  | 0.811     | 0.402     | 14.1   | 18.9   | 7840    | 5.0         |
| mistral-7b  | bnb-4bit  | 6.214  | 0.586  | 0.798     | 0.376     | 16.2   | 22.4   | 6500    | 4.6         |

## Reading the table

- **PPL**: lower is better. GPTQ / AWQ keep us within ~3% of FP16; bnb-4bit
  costs about 8% extra. bnb-8bit basically has no PPL hit.
- **MMLU / HellaSwag / HumanEval**: 0-1 accuracy. The drop from FP16 to 4-bit
  is 1-3 percentage points for GPTQ / AWQ and 2-4 points for bnb-4bit.
- **p50/p99 latency**: end-to-end ms for one request, c=1, prompt 512,
  gen 128. GPTQ + AWQ on Marlin kernels are the fastest; bnb-8bit is the
  slowest because of the dequantize-on-the-fly path.
- **Throughput (tps)**: total tokens/s across the bench point, including
  the prompt tokens.
- **GPU mem**: peak resident on the GPU during a steady-state bench point
  (max-num-seqs=64, KV cache included).

## Caveats

- We only ship one A100-80G column here. On smaller GPUs (e.g. 24G consumer
  cards) the gpu_memory_utilization knob has to come down and bnb-8bit may
  not fit at all for 70B-class models.
- Calibration set: 128 sequences x 2048 tokens from `wikitext-2-raw-v1`.
  Increasing N gives modest PPL improvements for GPTQ and AWQ.
- `humaneval` is run zero-shot; sampling temperature is 0 and we report
  pass@1.
