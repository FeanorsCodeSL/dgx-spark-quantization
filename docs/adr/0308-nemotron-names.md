# Cover source and runtime names in dense exceptions

The tested loader maps backbone to model but leaves regular expressions unchanged. Include wrapped and unwrapped forms of both names so it can find dense mixer weights. Source names alone caused a missing layer-zero input projection on load. Preserve the wrapper code and language model prefix so custom modules and their parameters resolve together.

Governs [Quantization](../specification/quantization/README.md), [Calibrate Nemotron Omni for compressed-tensors](../specification/quantization/awq-compressed-tensors.md) and [awq_compressed_tensors.py](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py).
