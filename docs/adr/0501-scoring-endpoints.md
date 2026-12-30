# Use chat for GSM8K and raw completions for multiple choice

GSM8K generation with the chat template produces message lists that the raw endpoint rejects. Send those messages through the chat adapter. MMLU and ARC-Challenge compare the likelihoods of answer choices, so send their continuations to the raw adapter without a chat template.

Governs [Evaluation](../specification/evaluation/README.md), [benchmark execution](../specification/evaluation/benchmark.md) and the [task arguments](../../tools/run_eval_full.sh).
