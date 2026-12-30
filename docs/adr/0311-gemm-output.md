# Write Qwen GEMM shards directly into the destination

Qwen GEMM renames temporary files individually inside the output directory and writes the index before the configuration. The reason for this choice was not recorded.

Governs [Quantization](../specification/quantization/README.md), [Verify a checkpoint or recover from a failed save](../specification/quantization/output.md) and [awq_gemm.py](../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py).
