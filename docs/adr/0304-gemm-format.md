# Pack Qwen weights with data-free rounding

Qwen needs a compact build that retains the vision stack. Streaming source shards and rounding from weight ranges avoids both a full model load and a calibration pass. Groups of 128, asymmetric zero points and the output lane order follow the QuantTrio AutoAWQ GEMM layout. Rounding the scale through FP16 before computing codes keeps the calculation consistent with stored scales.

Governs [Quantization](../specification/quantization/README.md), [Pack Qwen in AutoAWQ GEMM format](../specification/quantization/awq-gemm.md) and [awq_gemm.py](../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py).
