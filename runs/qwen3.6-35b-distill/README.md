# Qwen3.6 35B reasoning distill

Use this run to choose a conversion of [lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled](https://huggingface.co/lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled). The [comparison](REPORT.md) covers the original BF16 model and both local recipes on one NVIDIA DGX Spark (GB10, SM121a, 128 GiB unified memory, Ubuntu 24.04 aarch64).

## Identify the source

The BF16 evaluation references snapshot `9461222ba22e5ec299004c1bef5d932cdee26152`. Check the actual revision for each build. The FP8 recipe accepts a Hub ID without a revision argument. The [card lineage](../../docs/specification/run-management/card-profiles.md#qwen-lineage) covers Qwen3.5-MoE, the Claude Opus 4.7 reasoning distill, Apache-2.0 attribution and usage checks.

The model has about 35 billion parameters and activates about 3 billion per token. Its 40 layers mix full and linear attention. Each router selects eight of 256 experts alongside one shared expert. The source profile gives a hidden width of 2,048, expert width of 512, vocabulary of 248,320 and 262,144 positions with RoPE theta 10,000,000. The comparison tests a shorter context.

## Reproduce a build

1. [Prepare the environment](../../docs/specification/engineering/README.md#conventions), review the [memory guard](../../docs/specification/runtime/memory-guard.md) and [inspect the source](../../docs/specification/quantization/inspection.md) with the [Qwen inspector](recipes/inspect_modules.py).
2. Pick the matching command below and [verify the output](../../docs/specification/quantization/output.md). The [expert storage decision](../../docs/adr/0301-qwen-experts.md) explains the different loaders.
3. Follow the [comparison procedure](REPORT.md#reproduce-the-comparison). For FP8 use the [recorded launch settings and image processor check](../../docs/specification/runtime/model-arguments.md) even though the build contains only text weights.

| Use | Recipe and source | Model card |
|---|---|---|
| Text only | [Dynamic FP8](../../docs/specification/quantization/fp8-dynamic.md) · [writer](recipes/fp8_dynamic.py) | [FP8 profile](../../docs/specification/run-management/card-profiles.md#qwen-fp8-dynamic) |
| Retain vision and multi-token prediction weights | [Data-free GEMM](../../docs/specification/quantization/awq-gemm.md) · [writer](recipes/awq_gemm.py) | [AWQ profile](../../docs/specification/run-management/card-profiles.md#qwen-awq-int4) |

[Saved measurements](results/) · [All models](../../README.md#choose-a-model)
