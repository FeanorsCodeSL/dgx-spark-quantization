# Score every Muse choice with the benchmark harness

The [generated-answer pilot](0506-fitq-muse.md) measures visible responses on a small matched sample. Generating a letter cannot measure the likelihood of each MMLU option. ARC-Challenge also needs the probability of every token in each answer, including tokens that fall outside the server's top predictions.

Use the [pinned harness](0101-evaluation-dependency.md) for the original zero-shot questions and metric calculations. A local adapter scores the supplied continuations against the target model's distribution after each raw prefix. Group identical prefixes in bounded batches to share computation across choices while preserving every input row. Reject a changed token boundary because it changes the conditional probability being measured. Preserve the [chat-based GSM8K procedure](0501-scoring-endpoints.md) separately.

Keep question counts and task hashes with the [compact results](0503-retention.md) so reviewers can compare inputs with the archive without publishing the questions. Mark limited and single-subject runs as probes. These measurements do not establish the effect of compression without a [matched baseline](0502-baseline.md).

Governs [Evaluation](../specification/evaluation/README.md), [Muse multiple-choice scoring](../specification/evaluation/fitq-muse.md#score-multiple-choice) and the [adapter](../../runs/muse-glimmer-1.5-30b/recipes/muse_likelihood.py).
