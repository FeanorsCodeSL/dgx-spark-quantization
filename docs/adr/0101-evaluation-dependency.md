# Pin the evaluation harness

The benchmark driver runs the same harness across builds. The requirements fix `lm-eval` at 0.4.11 and set lower bounds for the other direct dependencies. The reason for this choice was not recorded.

Governs [Engineering](../specification/engineering/README.md), [requirements](../../requirements.txt) and the [benchmark driver](../../tools/run_eval_full.sh).
