# Evaluation
[System specification](../README.md)

Use this guide to check a served model or compare builds against a baseline. See the [glossary](../../../GLOSSARY.md) for terms.

## What it owns

Evaluation owns the text and media probes, the full benchmark driver, the [Muse tool and context checks](../runtime/fitq-muse.md#probe-and-stop), the [Muse pilot and likelihood scoring](fitq-muse.md), the evidence under `runs/*/results/` and the comparisons in the [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md), [Qwen](../../../runs/qwen3.6-35b-distill/REPORT.md) and [Muse](../../../runs/muse-glimmer-1.5-30b/REPORT.md) reports. [Runtime](../runtime/README.md) starts and stops the server.

## How it behaves

1. Confirm which model answers. Review [text replies](text.md) and, for a multimodal build, [individual media results](media.md) before relying on a pass count.
2. Run the [benchmark driver](benchmark.md) for each vLLM build and its own BF16 baseline. For [Muse on the RTX 5090](../../../runs/muse-glimmer-1.5-30b/REPORT.md#rtx-5090), check both [GSM8K filters](results.md) on chat replies. Use the separate scoring service to [score all choices](fitq-muse.md#score-multiple-choice) for MMLU and ARC-Challenge. The [frozen Spark pilot](fitq-muse.md#commands) provides a separate paired comparison with the original Muse.
3. Check completeness and uncertainty in the [full benchmark](results.md) or [pilot report](fitq-muse.md#interpret-the-report) before drawing conclusions.
4. Keep [Muse shard errors and BF16 agreement](../../../runs/muse-glimmer-1.5-30b/REPORT.md#measurements) separate from generated-answer scores and physical memory measurements.

## Where to change it

| Change | Start here |
|---|---|
| Prompts, matching or transcript | [Text probe](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py) |
| Sample assets, media requests or verdicts | [Media probe](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py) |
| Model check, task arguments or output layout | [Driver](../../../tools/run_eval_full.sh) |
| Muse tool replay, no-call and retrieval checks | [Probe command](../../../runs/muse-glimmer-1.5-30b/recipes/muse_probe.py) |
| Muse sample selection, visible answers or paired intervals | [Pilot command](../../../runs/muse-glimmer-1.5-30b/recipes/muse_eval.py) |
| Muse raw token boundaries, choice scores or completion checks | [Likelihood command](../../../runs/muse-glimmer-1.5-30b/recipes/muse_likelihood.py) |
| Interpretation of measurements | The affected run's `REPORT.md` and [source map](../implementation.md) |

## Source and verification

| Behavior | Implementation | Tests |
|---|---|---|
| Capture text replies | `call_chat` and `main` in `_smoke_probes.py` | [Text contract](stories/text.md#test-contract) |
| Record a verdict per input | `extract_text` and `run_probe` in `multimodal_smoke.py` | [Media contract](stories/media.md#test-contract) |
| Check the served name and collect task results | `served_check` and `run_task` in `run_eval_full.sh` | [Benchmark contract](stories/benchmark.md#test-contract) |
| Probe the launched Muse checkpoint | [`muse_probe.py`](../../../runs/muse-glimmer-1.5-30b/recipes/muse_probe.py) | [Probe tests](../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_probe.py) and [live contract](../runtime/stories/fitq-muse.md#test-contract) |
| Freeze questions and compare two complete Muse runs | `freeze`, `run` and `compare` in `muse_eval.py` | [Pilot contract](stories/fitq-muse.md#test-contract) |
| Score raw choices and keep validated aggregates | `score_requests` and `aggregate` in `muse_likelihood.py` | [Likelihood tests](../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_likelihood.py) |

## Outcomes to preserve

| Outcome | How to check it | Proving test |
|---|---|---|
| A reviewer can distinguish a match from a correct answer. | Read each response in the [transcript](text.md). | [Four visible answers](stories/text.md#test-contract) |
| A failed modality stays identifiable. | Inspect the [record for each input](media.md). | [Media verdict review](stories/media.md#test-contract) |
| A different first model blocks scoring. | Try an incorrect name against a known endpoint. | [Identity rejection](stories/benchmark.md#test-contract) |
| The comparison includes complete, attributable scores. | Match fresh files and counts to the [task log](results.md). | [Full result review](stories/benchmark.md#test-contract) |
| Muse scores refer to the same questions and settings. | Inspect [paired verdicts and uncertainty](fitq-muse.md#interpret-the-report). | [Matched inputs and replies](stories/fitq-muse.md#test-contract) |
| Full Muse multiple-choice scores include every question and every answer option. | Match [scope, counts, task hashes and metrics](fitq-muse.md#score-multiple-choice) to the archive. | [MATCH-02](stories/fitq-muse.md#test-contract) |
| Muse measurements identify the device and scope of each claim. | Match the [report](../../../runs/muse-glimmer-1.5-30b/REPORT.md) to [retained evidence](../../../runs/muse-glimmer-1.5-30b/results/). Verify that blank GSM8K replies remain in the denominator. | [Run evidence review](../run-management/stories/run.md#test-contract) |

## Surface

| Entry point | Authorization | Side effects | Response |
|---|---|---|---|
| `python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py NAME FILE` | Operator with permission to query the model and write the file | Sends four chat requests and replaces the transcript. | Prints the count. Exits 0 for four matches, 1 for any failed probe or 2 for wrong arity. |
| `python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py NAME DIR` | Operator authorized for the [full check](../../agents/verify.md#human-gated-full-sweeps), downloads and local writes | Caches inputs, sends three chat requests and replaces JSON and Markdown summaries. | Prints the count. Exits 0 for three passes, 1 for any failed probe or 2 for wrong arity. |
| `bash tools/run_eval_full.sh NAME TOKENIZER_DIR OUT_DIR` | Operator with explicit approval for a full benchmark, reviewed model code and write access | Creates task folders, queries the service, writes metrics and samples, and appends the log. | Prints task statuses. [Preflight exits 2–5](benchmark.md). Exit 0 can hide task failure. |
| [`muse_probe.py`](../runtime/fitq-muse.md#probe-and-stop) | Local operator with process and checkpoint access | Sends loopback requests and writes fresh probe JSON. | Exits 0 for all checks, 1 for a miss or invalid evidence and 2 for usage. |
| [`muse_eval.py freeze`, `run` and `compare`](fitq-muse.md#commands) | Local input and output access plus authorization to query the model for `run` | Writes one fresh JSON file per invocation. Only `run` contacts loopback. | Prints the path and manifest digest. Exits 0 on success, 2 on usage errors or 1 on validation or execution failure. |
| [`muse_likelihood.py`](fitq-muse.md#score-multiple-choice) | Authorized local scoring service, cached tasks and approval for a full benchmark | Sends raw token prefixes over loopback and writes a fresh aggregate JSON file. | Reports progress by task. Exits 0 on success, 2 for usage or 1 on scoring or validation failure. |

## Architectural decisions

- [Check the first served name](../../adr/0500-served-name.md)
- [Choose the endpoint by scoring method](../../adr/0501-scoring-endpoints.md)
- [Match the baseline conditions](../../adr/0502-baseline.md)
- [Keep compact evidence](../../adr/0503-retention.md)
- [Separate media acceptance from answer quality](../../adr/0504-media-verdicts.md)
- [Measure the supplied NVFP4 build](../../adr/0505-nvfp4.md)
- [Compare generated Muse answers on a frozen pilot](../../adr/0506-fitq-muse.md)
- [Score every Muse choice with the benchmark harness](../../adr/0507-muse-likelihood.md)

## Topics

- [Text](text.md) explains the transcript and its limits.
- [Media](media.md) explains fixtures, dependencies and per-input checks.
- [Benchmark](benchmark.md) covers preflight, task order and failures.
- [Results](results.md) traces a score to its inputs and baseline.
- [Muse](fitq-muse.md) covers the paired generation pilot and raw multiple-choice likelihoods.
