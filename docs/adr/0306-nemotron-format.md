# Use symmetric packed groups of 64 for Nemotron

The tested AutoAWQ kernel paths reject ungated squared-ReLU experts. The compressed-tensors W4A16 path supports that layout. Of the candidate group widths 32, 64 and 128, 64 is the largest that divides both 1,856 and 2,688. Explicit weight settings avoid the shorthand default of 128.

Governs [Quantization](../specification/quantization/README.md), [Calibrate Nemotron Omni for compressed-tensors](../specification/quantization/awq-compressed-tensors.md) and [awq_compressed_tensors.py](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py).
