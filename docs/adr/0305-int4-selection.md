# Concentrate INT4 on routed experts

Routed weights account for most of the storage. The recipes leave the first layer, recurrent state, attention, shared experts, routing, norms, embeddings and output head dense to limit error in sensitive or always active paths. Copying media components keeps the source interfaces available, and retaining the Qwen prediction head protects speculative decoding.

Governs [Quantization](../specification/quantization/README.md), [Pack Qwen in AutoAWQ GEMM format](../specification/quantization/awq-gemm.md), [Calibrate Nemotron Omni for compressed-tensors](../specification/quantization/awq-compressed-tensors.md) and [awq_gemm.py](../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py), [awq_compressed_tensors.py](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py), [_classify.py](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/_classify.py).
