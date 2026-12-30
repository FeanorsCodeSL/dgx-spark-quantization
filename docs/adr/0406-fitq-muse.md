# Measure Muse with one Lightning renderer

The reference and FITQ builds need comparable prompts, tool handling and cache precision. Pin Lightning, its native Muse renderer, the checkpoint template and tokenizer, and the same INT8 cache with one slot. Keep speculative decoding off for reference comparisons. Check a paired assistant separately and measure actual proposals. Require a matching local listener and exact token counts because an alias alone can hide a different process and a short answer can hide a shortened prompt. Label a VRAM budget on larger hardware as a simulation.

Governs [Runtime](../specification/runtime/README.md), [Muse checks](../specification/runtime/fitq-muse.md), [launcher](../../runs/muse-glimmer-1.5-30b/recipes/muse_serve.py) and [probe](../../runs/muse-glimmer-1.5-30b/recipes/muse_probe.py).
