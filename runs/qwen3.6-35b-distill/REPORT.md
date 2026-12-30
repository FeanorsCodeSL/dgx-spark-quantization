# Qwen3.6 35B build comparison

Use this report to weigh text scores against disk space and model features for the [Qwen reasoning distill](README.md). FP8 tracks BF16 most closely on MMLU. AWQ takes the least space and retains vision weights. These tasks measure text only.

| Build | Approximate size | Format and scope |
|---|---:|---|
| BF16 | 67 GiB | Original model |
| FP8 | 35 GiB | Nine shards, [dynamic W8A8](../../docs/specification/quantization/fp8-dynamic.md), text only without the multi-token prediction head |
| AWQ | 24 GiB | Six shards, [W4A16 GEMM](../../docs/specification/quantization/awq-gemm.md), round-to-nearest without calibration, vision and prediction head retained |

The FP8 build notes put peak anonymous resident memory near 92 GiB plus page cache. The GEMM writer streams source shards. These build estimates do not determine the serving budget. The [FP8 processor check](../../docs/specification/runtime/model-arguments.md#limits) applies even to a text-only checkpoint.

## Full text scores

Each cell gives a score and its standard error. GSM8K uses five examples per prompt on 1,319 items. MMLU uses zero across 14,042 items in 57 subjects. ARC-Challenge uses zero across 1,172 items. [Scoring rules](../../docs/specification/evaluation/results.md) explain the two answer filters and the two ARC metrics.

| Measure | BF16 | FP8 | AWQ |
|---|---:|---:|---:|
| MMLU accuracy | 0.8341 ± 0.0030 | 0.8332 ± 0.0030 | 0.8068 ± 0.0032 |
| GSM8K strict | 0.9447 ± 0.0063 | 0.9447 ± 0.0063 | 0.9386 ± 0.0066 |
| GSM8K flexible | 0.9447 ± 0.0063 | 0.9439 ± 0.0063 | 0.9416 ± 0.0065 |
| ARC-Challenge raw | 0.5478 ± 0.0145 | 0.5529 ± 0.0145 | 0.5648 ± 0.0145 |
| ARC-Challenge normalized | 0.5648 ± 0.0145 | 0.5708 ± 0.0145 | 0.5606 ± 0.0145 |

### Differences from BF16

Values are signed percentage points, calculated before rounding. Each comparison uses a single seed configuration. The standard errors above describe individual scores. They cannot establish the significance of a paired difference.

| Measure | FP8 | AWQ |
|---|---:|---:|
| MMLU accuracy | -0.09 | -2.73 |
| GSM8K strict | 0.00 | -0.61 |
| GSM8K flexible | -0.08 | -0.30 |
| ARC-Challenge raw | +0.51 | +1.71 |
| ARC-Challenge normalized | +0.60 | -0.43 |

The strict GSM8K totals match for FP8 and BF16. Equal counts cannot establish identical replies. AWQ gives up the most MMLU accuracy in the “Other” group. Its raw ARC score increases while the normalized score decreases. A comparison that reports only one of those scores would hide the reversal.

### MMLU detail

| Measure | BF16 | FP8 | AWQ |
|---|---:|---:|---:|
| Humanities | 0.7751 ± 0.0059 | 0.7756 ± 0.0059 | 0.7458 ± 0.0061 |
| Other | 0.8642 ± 0.0058 | 0.8671 ± 0.0058 | 0.8175 ± 0.0067 |
| Social sciences | 0.9074 ± 0.0051 | 0.9061 ± 0.0052 | 0.8902 ± 0.0055 |
| STEM | 0.8208 ± 0.0066 | 0.8148 ± 0.0066 | 0.8059 ± 0.0068 |

The MMLU files below include each subject's sample count and standard error. Subject extremes describe these samples only.

| Build | Highest subject | Lowest subject |
|---|---|---|
| BF16 | high school government and politics 0.9845 | global facts 0.5700 |
| FP8 | high school government and politics 0.9845 | global facts 0.5800 |
| AWQ | high school government and politics 0.9741 | virology 0.5482 |

## Evidence

Each log link gives elapsed time in hours, minutes and seconds. All three task statuses in each log equal zero. The last column counts occurrences of `API returned null content`. Warnings can include retries and do not give a count of incorrect answers.

| Build | Served name | Task summaries | Run log | Warnings |
|---|---|---|---:|---:|
| BF16 | `qwen3.6-bf16` | [MMLU](results/bf16_full/mmlu/qwen3.6-bf16/results_2026-04-27T22-24-58.809327.json) · [GSM8K](results/bf16_full/gsm8k/qwen3.6-bf16/results_2026-04-27T20-51-28.476549.json) · [ARC](results/bf16_full/arc_challenge/qwen3.6-bf16/results_2026-04-27T22-30-32.021915.json) | [2:45:27](results/bf16_full/run.log) | 3 |
| FP8 | `qwen3.6-fp8` | [MMLU](results/fp8_full/mmlu/qwen3.6-fp8/results_2026-04-27T19-15-13.337369.json) · [GSM8K](results/fp8_full/gsm8k/qwen3.6-fp8/results_2026-04-27T18-07-42.007616.json) · [ARC](results/fp8_full/arc_challenge/qwen3.6-fp8/results_2026-04-27T19-19-02.787785.json) | [1:58:58](results/fp8_full/run.log) | 5 |
| AWQ | `qwen3.6-awq-smoke` | [MMLU](results/awq_full/mmlu/qwen3.6-awq-smoke/results_2026-04-27T17-01-48.853710.json) · [GSM8K](results/awq_full/gsm8k/qwen3.6-awq-smoke/results_2026-04-27T16-12-19.281225.json) · [ARC](results/awq_full/arc_challenge/qwen3.6-awq-smoke/results_2026-04-27T17-04-39.550525.json) | [1:33:03](results/awq_full/run.log) | 0 |

The AWQ alias includes `smoke`. Its task counts cover the full sets.

## Reproduce the comparison

1. Use the [run index](README.md) to identify the source, hardware and recipe. Follow the [service prerequisites](../../docs/agents/verify.md#prerequisites-and-environment-setupteardown) before a live test. Record the exact checkpoint and its tokenizer.
2. [Launch one build](../../docs/specification/runtime/model-arguments.md) at a time. The comparison uses `ghcr.io/spark-arena/dgx-vllm-eugr-nightly-tf5:20260415`, parser `qwen3`, `fp8_e4m3` KV cache and 4,096 tokens. The allocation fraction is 0.70 for BF16 and 0.85 for both smaller builds. [Check identity and visible text](../../docs/specification/evaluation/text.md).
3. With authorization, [run the driver](../../docs/specification/evaluation/benchmark.md) into a fresh directory per build. The records use `lm-eval` 0.4.11, four concurrent requests, batch size one and no sample limit. The Python seed is 0 and the NumPy, PyTorch and few-shot seeds are 1234. GSM8K uses the same chat template hash across builds, temperature 0, top-p 1 and at most 1,024 generated tokens. MMLU and ARC use raw multiple-choice scoring.
4. [Audit the results](../../docs/specification/evaluation/results.md) against the linked files. Compare counts, settings and warnings before calculating differences. Keep per-sample replies locally for error analysis. Elapsed times include the full task sequence and cannot establish serving throughput.
