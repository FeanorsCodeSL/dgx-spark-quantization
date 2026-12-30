# Stream checkpoint tensors into shards

The default compressed serializer can exhaust memory before writing a shard. Nemotron frees media modules, compresses in memory and rereads dense media from source. All three writers flush groups of complete tensors to limit the extra output buffer and postpone final file names until the shard count is known.

Governs [Quantization](../specification/quantization/README.md), [Verify a checkpoint or recover from a failed save](../specification/quantization/output.md), [Calibrate Nemotron Omni for compressed-tensors](../specification/quantization/awq-compressed-tensors.md) and [fp8_dynamic.py](../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py), [awq_gemm.py](../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py), [awq_compressed_tensors.py](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py).
