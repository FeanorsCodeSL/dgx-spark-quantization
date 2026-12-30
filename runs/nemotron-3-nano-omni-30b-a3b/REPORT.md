# Nemotron 3 Nano Omni build comparison

Use this report to compare [Nemotron Omni](README.md) on text and to check which media requests return visible answers. NVIDIA NVFP4 comes closest to BF16 on MMLU. The local AWQ build has the highest strict GSM8K score, while BF16 leads with flexible extraction.

| Build | Approximate disk size | Format and scope |
|---|---:|---|
| BF16 | 66 GB | Original NVIDIA model, 17 shards |
| AWQ | 22 GiB | [Calibrated W4A16](../../docs/specification/quantization/awq-compressed-tensors.md), six shards with 21.34 GiB payload |
| NVIDIA NVFP4 | 21 GB | [NVIDIA comparison checkpoint](README.md#nvidia-alternatives), snapshot `889396e9cebaefdb69a469afc7bd111660f78eff` |

The AWQ build notes report 5,888 packed projections, 1,461 dense tensors and about 94.75 GiB peak resident memory (92.07 GiB at completion). The NVIDIA loader notes identify `modelopt_mixed` with ModelOpt FP8 and NVFP4 kernels including `FLASHINFER_CUTLASS` for experts. The [BF16 retry note](results/bf16_full/serve_retry_note.txt) records 61.59 GiB of weights and no cache blocks available at 0.45 utilization.

## Full text scores

Each cell gives a score and its standard error. GSM8K uses five examples per prompt on 1,319 items. MMLU uses zero across 14,042 items in 57 subjects. ARC-Challenge uses zero across 1,172 items. [Scoring rules](../../docs/specification/evaluation/results.md) explain the two answer filters and the two ARC metrics.

| Measure | BF16 | AWQ | NVFP4 |
|---|---:|---:|---:|
| MMLU accuracy | 0.7150 ± 0.0036 | 0.6904 ± 0.0037 | 0.7124 ± 0.0036 |
| GSM8K strict | 0.7900 ± 0.0112 | 0.7983 ± 0.0111 | 0.7589 ± 0.0118 |
| GSM8K flexible | 0.9090 ± 0.0079 | 0.8893 ± 0.0086 | 0.8992 ± 0.0083 |
| ARC-Challenge raw | 0.5239 ± 0.0146 | 0.5247 ± 0.0146 | 0.5230 ± 0.0146 |
| ARC-Challenge normalized | 0.5631 ± 0.0145 | 0.5589 ± 0.0145 | 0.5401 ± 0.0146 |

### Differences from BF16

Values are signed percentage points, calculated before rounding. Each comparison uses a single seed configuration. The standard errors above describe individual scores. They cannot establish the significance of a paired difference.

| Measure | AWQ | NVFP4 |
|---|---:|---:|
| MMLU accuracy | -2.46 | -0.26 |
| GSM8K strict | +0.83 | -3.11 |
| GSM8K flexible | -1.97 | -0.99 |
| ARC-Challenge raw | +0.09 | -0.09 |
| ARC-Challenge normalized | -0.43 | -2.30 |

Both conversions fall within the run's absolute checks of 6 points on MMLU, 4 on strict GSM8K and 5 on raw ARC. BF16 meets the MMLU floor of 0.70 and the raw ARC range of 0.40–0.70. **BF16 misses the strict GSM8K floor of 0.85.** Flexible extraction measures a different outcome. Check individual replies, formatting and truncation before attributing the gaps to any one cause.

### MMLU detail

| Measure | BF16 | AWQ | NVFP4 |
|---|---:|---:|---:|
| Humanities | 0.6385 ± 0.0066 | 0.6198 ± 0.0067 | 0.6410 ± 0.0066 |
| Other | 0.7708 ± 0.0072 | 0.7502 ± 0.0074 | 0.7644 ± 0.0073 |
| Social sciences | 0.7982 ± 0.0071 | 0.7732 ± 0.0074 | 0.7907 ± 0.0072 |
| STEM | 0.6930 ± 0.0079 | 0.6562 ± 0.0082 | 0.6911 ± 0.0080 |

The MMLU files below include each subject's sample count and standard error. Subject extremes describe these samples only.

| Build | Highest subject | Lowest subject |
|---|---|---|
| BF16 | marketing 0.9188 | moral scenarios 0.4134 |
| AWQ | marketing 0.8889 | moral scenarios 0.4212 |
| NVFP4 | marketing 0.9103 | moral scenarios 0.4346 |

## Evidence

Each log link gives elapsed time in hours, minutes and seconds. All three task statuses in each log equal zero. The last column counts occurrences of `API returned null content`. Warnings can include retries and do not give a count of incorrect answers.

| Build | Served name | Task summaries | Run log | Warnings |
|---|---|---|---:|---:|
| BF16 | `nemotron-omni-bf16` | [MMLU](results/bf16_full/mmlu/nemotron-omni-bf16/results_2026-05-01T08-44-32.988561.json) · [GSM8K](results/bf16_full/gsm8k/nemotron-omni-bf16/results_2026-05-01T07-08-15.256862.json) · [ARC](results/bf16_full/arc_challenge/nemotron-omni-bf16/results_2026-05-01T08-49-55.588052.json) | [3:37:25](results/bf16_full/run.log) | 73 |
| AWQ | `nemotron-omni-awq-ct` | [MMLU](results/awq_full/mmlu/nemotron-omni-awq-ct/results_2026-05-01T02-40-27.040417.json) · [GSM8K](results/awq_full/gsm8k/nemotron-omni-awq-ct/results_2026-05-01T01-53-59.036217.json) · [ARC](results/awq_full/arc_challenge/nemotron-omni-awq-ct/results_2026-05-01T02-43-12.473144.json) | [1:55:48](results/awq_full/run.log) | 91 |
| NVFP4 | `nemotron-omni-nvfp4` | [MMLU](results/nvfp4_full/mmlu/nemotron-omni-nvfp4/results_2026-05-01T04-47-58.908374.json) · [GSM8K](results/nvfp4_full/gsm8k/nemotron-omni-nvfp4/results_2026-05-01T03-43-58.735164.json) · [ARC](results/nvfp4_full/arc_challenge/nemotron-omni-nvfp4/results_2026-05-01T04-50-20.617379.json) | [1:58:55](results/nvfp4_full/run.log) | 86 |

## Text check

The [AWQ chat transcript](results/awq_ct_smoke.txt) advertises 8,192 tokens. At a 32-token generation budget, the 2+2 prompt ends with `length` and null content. At 128 it returns “2+2 equals 4.” with `stop`. This single question cannot establish the [four-prompt check](../../docs/specification/evaluation/text.md). NVIDIA NVFP4 has a verified evaluation alias but no standalone visible answer for 17 × 23 in the saved evidence.

## Media checks

Each row uses the AWQ service and the comparison image tag. Counts reflect the [probe's verdict rules](../../docs/specification/evaluation/media.md).

| Serving environment and raw record | Image | Audio | Video | Script passes |
|---|---|---|---|---:|
| [Base image](results/multimodal_smoke/multimodal_smoke.json) | Pass, null content | HTTP 500 | Visible description | 2/3 |
| [With `av` and `soundfile` before startup](results/multimodal_smoke_audio_extra/multimodal_smoke.json) | Pass, null content | Visible description | Visible description | 3/3 |

Both image replies stop at the 512-token limit. The script finds “duck” in the reasoning alone. Neither row supplies a visible image answer. The base audio error mentions `PlaceholderModule`. The second setup returns a description of a voice recording. The difference is consistent with a dependency issue. These records isolate neither package and do not establish description accuracy.

To verify the result, [check the model identity](../../docs/specification/evaluation/text.md), then use the [authorized media command](../../docs/agents/verify.md#human-gated-full-sweeps) with the same fixtures in separate output directories for each approved environment. Compare `raw_message.content`, `finish_reason` and `error` with the records above and review each visible answer against the fixture.

## Reproduce the comparison

1. Use the [run index](README.md) to identify the source, hardware and recipe. Follow the [service prerequisites](../../docs/agents/verify.md#prerequisites-and-environment-setupteardown) before a live test. Record the exact checkpoint and its tokenizer.
2. [Launch one build](../../docs/specification/runtime/model-arguments.md) at a time. The comparison uses `ghcr.io/spark-arena/dgx-vllm-eugr-nightly-tf5:20260428`, parser `nemotron_v3`, `fp8_e4m3` KV cache and 4,096 tokens. The allocation fraction is 0.70 for BF16 and 0.55 for both smaller builds. [Check identity and visible text](../../docs/specification/evaluation/text.md).
3. With authorization, [run the driver](../../docs/specification/evaluation/benchmark.md) into a fresh directory per build. The records use `lm-eval` 0.4.11, four concurrent requests, batch size one and no sample limit. The Python seed is 0 and the NumPy, PyTorch and few-shot seeds are 1234. GSM8K uses the same chat template hash across builds, temperature 0, top-p 1 and at most 1,024 generated tokens. MMLU and ARC use raw multiple-choice scoring.
4. [Audit the results](../../docs/specification/evaluation/results.md) against the linked files. Compare counts, settings and warnings before calculating differences. Keep per-sample replies locally for error analysis. Elapsed times include the full task sequence and cannot establish serving throughput.
