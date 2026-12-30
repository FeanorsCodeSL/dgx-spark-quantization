# Compare a build with its baseline
[Evaluation](../README.md) · [User stories](../../stories.md)

Use this contract to check which model a score belongs to and whether the comparison is complete.

## User Stories

### Benchmark integrity

#### EVAL-01 — Check the model before scoring

**Story.** As a model operator, I want the benchmark to check the model name, so that I can avoid assigning scores to the wrong build.

- **AC1:** Given a different first model name on the server, when I start the benchmark, then it reports the mismatch and stops before scoring.
- **AC2:** Given no arguments, when I start the benchmark, then it tells me which three inputs to supply.

#### EVAL-02 — Trace each difference to a measurement

**Story.** As a model reviewer, I want to compare complete results with the original model, so that I can judge which scores change.

- **AC1:** Given a completed run in a fresh directory, when I review its output, then I can check the model, task status and item count for each of the three tasks.
- **AC2:** Given matching baseline and build runs, when I compare their scores, then I can tell which scores rise or fall and see each score's uncertainty.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| EVAL-01 | AC1 | Identity rejection. After [setup and identity verification](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks), use the [authorized full command](../../../agents/verify.md#human-gated-full-sweeps) with `wrong-name` and `"$out/rejected"`. Require exit 5, both names and no task output. Empty directories can exist. |
| EVAL-01 | AC2 | Driver usage. Run `bash tools/run_eval_full.sh` and require usage on stderr and exit 2. |
| EVAL-02 | AC1 | Full result review. Run the [full check](../../../agents/verify.md#human-gated-full-sweeps) and [validate](../results.md) all three task codes, fresh JSON files, names and effective counts. |
| EVAL-02 | AC2 | Baseline arithmetic. Follow the [comparison procedure](../results.md) for all five metrics using the [Qwen](../../../../runs/qwen3.6-35b-distill/REPORT.md) and [Nemotron](../../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) evidence. |

These are manual checks. Saved scores cover arithmetic only. A matching name cannot prove the identity of the underlying weights.
