# Stage FP8 and Nemotron beside their destinations

Readers need a complete set of shards and metadata together. A sibling directory permits a single final rename on the same filesystem and keeps partial saves separate. Rejecting occupied destinations helps prevent mixed checkpoints.

Governs [Quantization](../specification/quantization/README.md), [Verify a checkpoint or recover from a failed save](../specification/quantization/output.md) and [fp8_dynamic.py](../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py), [awq_compressed_tensors.py](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py).
