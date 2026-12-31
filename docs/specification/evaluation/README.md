# Evaluation
[System specification](../README.md)

Use this guide to check a served model or compare builds against a baseline. See the [glossary](../../../GLOSSARY.md) for terms.

## What it owns

Evaluation owns the text and media probes, the full benchmark driver, the evidence under `runs/*/results/` and the comparisons in the [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) and [Qwen](../../../runs/qwen3.6-35b-distill/REPORT.md) reports. [Runtime](../runtime/README.md) starts and stops the server. Evaluation also documents the separate [Holo4-27B pilot methods](../../../runs/holo4-27b/REPORT.md).

## How it behaves

For Holo4-27B, match the [pack identities and runtime](../../../runs/holo4-27b/README.md) and apply the [paired scoring rules](../../../runs/holo4-27b/REPORT.md#paired-scoring-and-limits) within each pilot. Check the [pilot results](../../../runs/holo4-27b/REPORT.md) against the [numeric summaries](../../../runs/holo4-27b/results/pilot.json).

For the full DGX Spark comparisons, follow these steps.

1. Confirm which model answers. Review [text replies](text.md) and, for a multimodal build, [individual media results](media.md) before relying on a pass count.
2. Run the [benchmark driver](benchmark.md) for each build and its own BF16 baseline.
3. [Check completeness and compare scores](results.md) before drawing conclusions.

## Where to change it

| Change | Start here |
|---|---|
| Prompts, matching or transcript | [Text probe](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py) |
| Sample assets, media requests or verdicts | [Media probe](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py) |
| Model check, task arguments or output layout | [Driver](../../../tools/run_eval_full.sh) |
| Interpretation of measurements | The affected run's `REPORT.md` and [source map](../implementation.md) |

## Source and verification

| Behavior | Implementation | Tests |
|---|---|---|
| Capture text replies | `call_chat` and `main` in `_smoke_probes.py` | [Text contract](stories/text.md#test-contract) |
| Record a verdict per input | `extract_text` and `run_probe` in `multimodal_smoke.py` | [Media contract](stories/media.md#test-contract) |
| Check the served name and collect task results | `served_check` and `run_task` in `run_eval_full.sh` | [Benchmark contract](stories/benchmark.md#test-contract) |

## Outcomes to preserve

| Outcome | How to check it | Proving test |
|---|---|---|
| A reviewer can distinguish a match from a correct answer. | Read each response in the [transcript](text.md). | [Four visible answers](stories/text.md#test-contract) |
| A failed modality stays identifiable. | Inspect the [record for each input](media.md). | [Media verdict review](stories/media.md#test-contract) |
| A different first model blocks scoring. | Try an incorrect name against a known endpoint. | [Identity rejection](stories/benchmark.md#test-contract) |
| The comparison includes complete, attributable scores. | Match fresh files and counts to the [task log](results.md). | [Full result review](stories/benchmark.md#test-contract) |
| Readers can distinguish a Holo4-27B miss from incomplete evidence. | Check the case list and the rule for missing attempts. | [Pilot scope and scoring](stories/benchmark.md#test-contract) |

## Surface

| Entry point | Authorization | Side effects | Response |
|---|---|---|---|
| `python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py NAME FILE` | Operator with permission to query the model and write the file | Sends four chat requests and replaces the transcript. | Prints the count. Exits 0 for four matches, 1 for any failed probe or 2 for wrong arity. |
| `python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py NAME DIR` | Operator authorized for the [full check](../../agents/verify.md#human-gated-full-sweeps), downloads and local writes | Caches inputs, sends three chat requests and replaces JSON and Markdown summaries. | Prints the count. Exits 0 for three passes, 1 for any failed probe or 2 for wrong arity. |
| `bash tools/run_eval_full.sh NAME TOKENIZER_DIR OUT_DIR` | Operator with explicit approval for a full benchmark, reviewed model code and write access | Creates task folders, queries the service, writes metrics and samples, and appends the log. | Prints task statuses. [Preflight exits 2–5](benchmark.md). Exit 0 can hide task failure. |

## Architectural decisions

- [Check the first served name](../../adr/0500-served-name.md)
- [Choose the endpoint by scoring method](../../adr/0501-scoring-endpoints.md)
- [Match the baseline conditions](../../adr/0502-baseline.md)
- [Keep compact evidence](../../adr/0503-retention.md)
- [Separate media acceptance from answer quality](../../adr/0504-media-verdicts.md)
- [Measure the supplied NVFP4 build](../../adr/0505-nvfp4.md)

## Topics

- [Text](text.md) explains the transcript and its limits.
- [Media](media.md) explains fixtures, dependencies and per-input checks.
- [Benchmark](benchmark.md) covers preflight, task order and failures.
- [Results](results.md) traces a score to its inputs and baseline.
