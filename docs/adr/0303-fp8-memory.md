# Convert Qwen FP8 in place

The one-shot Qwen calibration adapter holds expanded experts alongside the fused weights and exhausts Spark memory. CPU placement avoids duplicate mapping, and one expert slice at a time bounds floating-point workspace. The 105 GiB resident memory check allows the observed late-layer peak above 90 GiB while leaving room below the default process guard for a diagnostic.

Governs [Quantization](../specification/quantization/README.md), [Convert Qwen text to dynamic FP8](../specification/quantization/fp8-dynamic.md) and [fp8_dynamic.py](../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py).
