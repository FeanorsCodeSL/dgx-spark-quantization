# Compare a build's predictions with the original
[Evaluation](../README.md) · [User stories](../../stories.md)

Use these criteria to verify the [documented procedure](../drift.md).

## User Stories

### Measure drift from BF16

#### DRIFT-01 — See what compression changed

**Story.** As a model builder, I want to measure how far a compressed model moves from the original, so that I can choose between builds before packing one.

- **AC1:** Given two builds scored on the same conversations, when I compare them, then I see which is closer for each kind of content and how certain that is.
- **AC2:** Given the saved scores, when I repeat the arithmetic, then I get the figures in the report.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| DRIFT-01 | AC1 | Manual [reference and scoring run](../drift.md#flow) for two builds. Require equal record IDs and position counts. |
| DRIFT-01 | AC2 | In [drift.json](../../../../runs/holo4-27b/results/drift.json), divide the summed `sum_kld` of `stock` by that of `k22` for all records and for each domain. Require the `b_over_a_ratio` values in `paired.k22_vs_stock` within 0.002. |
