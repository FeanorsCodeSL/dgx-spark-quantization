# Use dynamic FP8 for Qwen text

The text build targets the compressed-tensors FP8 preset without a calibration corpus. Per-channel E4M3 weights and per-token inputs let it include attention and shared projections while avoiding stored activation scales. It protects recurrent state, routing, embeddings and output precision by keeping those components dense. Removing vision and multi-token prediction saves memory for the text task.

Governs [Quantization](../specification/quantization/README.md), [Convert Qwen text to dynamic FP8](../specification/quantization/fp8-dynamic.md) and [fp8_dynamic.py](../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py).
