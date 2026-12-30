# Check the first advertised model before scoring

A server can still be serving a different checkpoint. The driver compares the requested name with the first ID from the models endpoint and stops on a mismatch to avoid attributing scores to the wrong build. The probes rely on the operator's preflight.

Governs [Evaluation](../specification/evaluation/README.md), [benchmark](../specification/evaluation/benchmark.md), [text](../specification/evaluation/text.md), [media](../specification/evaluation/media.md), the [driver](../../tools/run_eval_full.sh) and the [service check](../agents/verify.md#fast-per-ticket--per-bug-live-checks).
