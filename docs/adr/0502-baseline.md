# Compare each build with its own BF16 baseline under matched conditions

Different serving and scoring choices can change a score independently of the weights. Hold the vLLM image, KV cache dtype, context length, reasoning parser, prompts, task configuration, generation settings, seeds and harness version constant within a comparison. Pair each build with its own tokenizer and record necessary memory adjustments. This keeps the comparison interpretable without assuming every difference comes from quantization.

Governs [Evaluation](../specification/evaluation/README.md), [benchmark execution](../specification/evaluation/benchmark.md), [result interpretation](../specification/evaluation/results.md), the [driver](../../tools/run_eval_full.sh), [Qwen report](../../runs/qwen3.6-35b-distill/REPORT.md) and [Nemotron report](../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md).
