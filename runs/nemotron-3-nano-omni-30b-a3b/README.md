# Nemotron 3 Nano Omni 30B reasoning model

Use this run for [nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16), snapshot `d15962741057ae3a07147df504060e9f0838224e`. The [comparison and media checks](REPORT.md) cover one NVIDIA DGX Spark (GB10, SM121a, 128 GiB unified memory). Check the [model card profile](../../docs/specification/run-management/card-profiles.md#nemotron-omni-awq-int4) for NVIDIA Open Model Agreement terms, notices and build attribution.

## Identify the source

The 30-billion-parameter model activates about 3 billion parameters per token. The `NemotronH_Nano_Omni_Reasoning_V3` wrapper contains `NemotronHForCausalLM`. Review its custom Python files before enabling remote code. Compare the source configuration to the [module inventory](results/module_inspection.txt).

| Component | Source characteristics |
|---|---|
| Language model | 52 blocks, hidden width 2,688, vocabulary 131,072, untied embeddings |
| Mixture of experts | 23 blocks, six of 128 routed experts per token plus one shared expert, widths 1,856 and 3,712 respectively, squared ReLU |
| Grouped-query attention | Six blocks, 32 query and two key/value heads of width 128, RoPE theta 10,000 |
| Mamba2 | 23 blocks, 64 heads of width 64, state size 128, kernel 4, expansion 2, chunk size 128, time steps 0.001–0.1 and SiLU |
| RADIO CRADIO v2-H | Vision width 1,280, projector width 20,480, image size 512, patch size 16, separate video embedder, up to 13,312 patches |
| Parakeet | 24 layers, width 1,024, intermediate width 4,096, eight heads, eightfold subsampling, 128 mel bins, 16 kHz |

## Reproduce a build

1. [Prepare the environment](../../docs/specification/engineering/README.md#conventions) and [review the memory guard](../../docs/specification/runtime/memory-guard.md). [Inspect the source](../../docs/specification/quantization/inspection.md) with the [Nemotron inspector](recipes/inspect_modules.py). Check the `mlp1` bridge separately.
2. Follow the [calibrated AWQ preflight and conversion](../../docs/specification/quantization/awq-compressed-tensors.md) with the [local writer](recipes/awq_compressed_tensors.py). [Verify the checkpoint](../../docs/specification/quantization/output.md).
3. Follow the [comparison procedure](REPORT.md#reproduce-the-comparison) and [review media responses](REPORT.md#media-checks). Keep different dependency sets separate.

## NVIDIA alternatives

The [NVFP4 build](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4) supplies the external comparison. The [FP8 build](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8) has no local measurement here. This run generates neither NVIDIA variant.

[Saved measurements](results/) · [All models](../../README.md#choose-a-model)
