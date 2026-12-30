# <MODEL_NAME> comparison

Use this report to compare the [source model](README.md) with its converted builds. <MEASURED_TRADEOFF_AND_LIMITS>

## Conditions

1. Identify the source revision, hardware and [recipe](recipes/) in the run index. Record the format, conversion settings, retained features and measured size for each build.
2. Follow the [serving procedure](../../docs/specification/runtime/serving.md) and record image, served ID, tokenizer, context, parser, cache precision and memory budget. Explain any differences from the baseline.
3. Record the [probe results](../../docs/specification/evaluation/README.md) separately from the [benchmark](../../docs/specification/evaluation/benchmark.md). Include harness version, endpoint, template, seeds, example counts, generation settings and task statuses.

## Measurements

Use one row per build and metric, including the baseline. Replace the evidence fields with direct links to the [tracked results](results/) and logs.

| Build | Task and metric | Items | Score ± standard error | Difference from BF16 in percentage points | Evidence |
|---|---|---:|---:|---:|---|
| <BUILD> | <TASK_AND_METRIC> | <COUNT> | <SCORE_AND_ERROR> | <SIGNED_DIFFERENCE> | <SUMMARY_AND_LOG> |

## Interpretation

[Check the differences](../../docs/specification/evaluation/results.md) against unrounded measurements. Describe visible answers, warnings, missed thresholds, uncertainty and unmeasured capabilities. <OBSERVATIONS_AND_LIMITATIONS>

[Card profiles](../../docs/specification/run-management/card-profiles.md) · [Run index](README.md)
