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

**Story.** As a model reviewer, I want to know which model serves as the reference and which tasks count, so that I can tell what a difference means.

- **AC1:** Given a full text benchmark in a fresh directory, when I review its output, then I can check the model, task status and item count for each of the three tasks.
- **AC2:** Given matching full text benchmarks for the baseline and build, when I compare their scores, then I can tell which scores rise or fall and see each score's uncertainty.
- **AC3:** Given the Holo4-27B methods, when I review either pilot, then I can identify the model files, reference, tasks, changes to the benchmark and limits on what I can conclude.
- **AC4:** Given a Holo4-27B task, when I compare a candidate's outcome with stock, then I can tell who wins, when a mistake counts and when missing evidence prevents a comparison.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| EVAL-01 | AC1 | Identity rejection. After [setup and identity verification](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks), use the [authorized full command](../../../agents/verify.md#human-gated-full-sweeps) with `wrong-name` and `"$out/rejected"`. Require exit 5, both names and no task output. Empty directories can exist. |
| EVAL-01 | AC2 | Driver usage. Run `bash tools/run_eval_full.sh` and require usage on stderr and exit 2. |
| EVAL-02 | AC1 | Full result review. Run the [full check](../../../agents/verify.md#human-gated-full-sweeps) and [validate](../results.md) all three task codes, fresh JSON files, names and effective counts. |
| EVAL-02 | AC2 | Baseline arithmetic. Follow the [comparison procedure](../results.md) for all five metrics using the [Qwen](../../../../runs/qwen3.6-35b-distill/REPORT.md) and [Nemotron](../../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) evidence. |
| EVAL-02 | AC3 | Pilot scope. From [Evaluation](../README.md), locate the pack hashes, runtime and reference. List each suite's task IDs, adaptations and limits on inference. |
| EVAL-02 | AC4 | Pilot scoring. Apply the [paired rules](../../../../runs/holo4-27b/REPORT.md#paired-scoring-and-limits) to a stock miss and a candidate pass. Require a win with the full denominator. Remove the stock attempt and require an incomplete comparison. |

These are manual checks. Saved scores cover arithmetic only. A matching name cannot prove the identity of the underlying weights. The pilot checks assess the documentation only.
