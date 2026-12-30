# Inspect the loaded model on CPU

A configuration describes dimensions but omits some module names. Both inspectors load the full CPU model and enumerate names and classes to distinguish routers from expert projections. Nemotron requests eager attention so structural inspection can run without FlashAttention 2.

Governs [Quantization](../specification/quantization/README.md), [Inspect a source model](../specification/quantization/inspection.md) and [Qwen inspect_modules.py](../../runs/qwen3.6-35b-distill/recipes/inspect_modules.py), [Nemotron inspect_modules.py](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/inspect_modules.py).
