# Export the complete Muse next-token distribution

Multiple-choice evaluation needs the probability of each candidate token, including those outside Lightning's reported top 20. Use a separate build from a clean pinned archive so the serving binary, kernels and checkpoints stay unchanged. Accept the exact numeric prefix on loopback and sample once from the target. A single output token leaves no positions for speculative verification. Disable prefix reuse and reject penalties, grammar and sampling filters.

Copy only the final FP32 logits from the synchronized target to a private, exclusive file. Bind both response and file to a fresh request seed. Validate the full vector, token counts and greedy choice before using FP64 normalization. This permits scores for unlikely choices without storing prompts or passing the full vector through JSON.

Governs [Runtime](../specification/runtime/README.md), [Muse scoring](../specification/runtime/fitq-muse.md#score-raw-prefixes) and the [scoring adapter](../../runs/muse-glimmer-1.5-30b/recipes/muse_score_runtime.py).
