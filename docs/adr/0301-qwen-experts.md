# Match Qwen expert storage to each loader

Both conversions start with fused expert parameters. The FP8 writer preserves them under the language model prefix because the tested conditional-generation mapper recognizes fused projection names. It keeps the outer configuration for renderer initialization even with text-only weights. The AutoAWQ GEMM path needs separate expert projections for the MoE weight loader, so its writer splits the converted layers. Interchanging these layouts can leave the loader without the expected keys.

Governs [Quantization](../specification/quantization/README.md), [Convert Qwen text to dynamic FP8](../specification/quantization/fp8-dynamic.md), [Pack Qwen in AutoAWQ GEMM format](../specification/quantization/awq-gemm.md) and [fp8_dynamic.py](../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py), [awq_gemm.py](../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py).
