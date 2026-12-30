# Muse Glimmer 1.5 30B model run

Use this guide to check the original model, compress its text weights with FITQ 2.0.4 and reproduce the [tuned build](REPORT.md#scale-tuning). The [Spark pilot](REPORT.md#generated-answers) compares answers with the original. The [RTX 5090 tests](REPORT.md#rtx-5090) measure desktop speed and accuracy. Check the [retrieval and memory limits](REPORT.md#interpretation) before choosing hardware.

## Identify the source

| Property | Value |
|---|---|
| Source | Meta’s [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) at `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. Check the Apache 2.0 license and [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/USAGE_POLICY.md). |
| Architecture | [Transformers](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) `MuseGlimmerForConditionalGeneration`, dense text decoder, hidden width 6,656 and vocabulary 202,048. No model-supplied Python runs. |
| Stored weights | 29,776,626,688 parameters including vision. Text and output head account for 27,854,780,928. These counts describe storage. The decoder has no expert router. |
| [Attention and positions](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json) | 39 layers use a 2,048-token sliding window and rotary positions. The other 13 attend globally without rotary positions. The configuration allows 1,048,576 positions. This run tests up to 65,536 tokens including output. |
| Scope | The conversion omits the vision tower, adapter and projection. The optional [Meta DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) proposes tokens for the matching text model to verify. It cannot serve requests independently. |
| Conversion host | Linux on a DGX Spark with one NVIDIA GB10 and local NVMe. See [conditions and costs](REPORT.md#conditions). |

## Reproduce a build

Use Bash at the repository root. Reserve a fresh directory on local NVMe for inputs, outputs and logs. Keep the same `FROOT` in each shell. The commands in the linked sections share shell variables.

```bash
export FROOT="$PWD/artifacts/muse-fitq"
mkdir "$FROOT" || exit 1
```

1. [Check the memory guard](../../docs/specification/runtime/memory-guard.md#check-the-scope) and [prepare the dedicated conversion environment](../../docs/specification/quantization/fitq-muse.md#setup). Stage the [pinned files](recipes/muse_source.json) in `$FROOT/muse` and optionally `$FROOT/assistant`. Include the compiler and Python development headers matching the interpreter for CUDA and Triton builds.
2. [Run the BF16 check](../../docs/specification/quantization/fitq-muse.md#parity) with [muse_parity.py](recipes/muse_parity.py). Stop on any disagreement. Generate a fresh local `parity.json` because the [redacted evidence](results/preflight.json) omits the local source path.
3. [Plan and dry-run 10G](../../docs/specification/quantization/fitq-muse.md#build) with [muse_build.py](recipes/muse_build.py). Check the storage estimate and free space. On an authorized host continue through `convert`, `heal` and `select`. Keep the first conversion intact. If the device lacks room, use a fresh 9.25G trial and report both outcomes.
4. [Inspect the verification records](../../docs/specification/quantization/fitq-muse.md#evidence). Use `$trial/raw` or `$trial/healed` according to a valid `selection.json`. To test drafting, run the optional `draft` stage against that exact selection and check `pair.json`.

## Compare on one GPU

Use this sequence for the Linux Spark pilot. For the desktop tests, follow the [Windows comparison](#compare-on-windows).

1. [Prepare Lightning](../../docs/specification/runtime/fitq-muse.md#prepare-the-runtime) for the actual GPU. In a separate [scoring environment](../../docs/specification/evaluation/fitq-muse.md#scoring-environment) set `source_model="$FROOT/muse"` and `fitq="$FROOT/fitq"`. [Freeze the questions](../../docs/specification/evaluation/fitq-muse.md#commands) with [muse_eval.py](recipes/muse_eval.py) before collecting replies.
2. In the serving shell set `SRC="$FROOT/muse"` and `TARGET` to the selected directory. [Launch one build](../../docs/specification/runtime/fitq-muse.md#launch-one-build) with [muse_serve.py](recipes/muse_serve.py). Use a fresh session directory for each row below. Match the served name, checkpoint, launch record and loopback URL in each client.
3. [Probe text, tools and context](../../docs/specification/runtime/fitq-muse.md#probe-and-stop) with [muse_probe.py](recipes/muse_probe.py). Record every miss. For each no-draft build, verify the live identity and [collect its answers](../../docs/specification/evaluation/fitq-muse.md#commands) before stopping that service. Stop the owned processes and check the port before changing builds.
4. [Score the paired replies](../../docs/specification/evaluation/fitq-muse.md#commands) and [interpret the intervals](../../docs/specification/evaluation/fitq-muse.md#interpret-the-report). Review speed, memory and [draft acceptance](../../docs/specification/runtime/fitq-muse.md#read-the-evidence) separately.

| Build | Served name in the example | Placement and purpose |
|---|---|---|
| Original BF16 | `muse-bf16` | GPU embeddings, uncapped reference |
| Selected FITQ | `muse-fitq` | Host embeddings, GPU layers, 11 GiB serving budget |
| Selected FITQ with assistant | `muse-fitq-draft` | Same budget with `DRAFT="$trial/draft"`. Use for speed and behavior checks only. |

A limit on a larger device simulates a memory budget. Check peak memory, paging and retrieval on physical 12 GB hardware before claiming a fit.

## Compare on Windows

Follow the [RTX 5090 commands](results/rtx-5090.md) to build the Windows binaries, start the pair and repeat the measurements.

1. Match the tuned target and assistant to the [build record](results/build.json). Check `healed.weights_sha256` against `pair.target_sha256` and `draft.weights_sha256` against `pair.draft_sha256`.
2. Use the ordinary Lightning service for [speed and GSM8K](REPORT.md#rtx-5090). Save the [reference probabilities](../../docs/specification/runtime/fitq-muse.md#check-scoring) before stopping it. Confirm the worker and listener have exited.
3. Use a [separate scoring build](../../docs/specification/runtime/fitq-muse.md#score-raw-prefixes) with the same weights. Verify its probabilities before [scoring MMLU and ARC-Challenge](../../docs/specification/evaluation/fitq-muse.md#score-multiple-choice). Run one task at a time.

## Local card

Prepare the [Muse package](../../docs/specification/run-management/card-profiles.md#muse-glimmer-15-30b-fitq) in a fresh directory under `artifacts/` outside the verified trial. Editing a sealed build can prevent resuming. Keep the weights, finished `README.md`, raw replies and datasets out of Git. Track only the reviewed [measurements](results/) and [report](REPORT.md).

For this pair the staged package contains 24 files. Copy the 15 verified `healed` files other than its generated `README.md` to the root and all four `draft` files to `dflash2/`. Prepare the replacement card in the staging root. Include `LICENSE` and `USAGE_POLICY.md` for each component at its own level. The target already includes `LICENSE`. Compare both sets with the [pinned Meta revisions](#identify-the-source). At those revisions the two licenses share SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` and the two usage policies share `d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af`. Recheck upstream notices if either revision changes.

Write `SHA256SUMS` last with one digest for each of the other 23 files using relative paths. Recheck the list and hashes, [review the card](../../docs/specification/run-management/model-card.md) and test the staged pair with the ordinary server. Keep each download outside the build and staging trees. Follow the [separate publishing procedure](../../docs/specification/run-management/publication.md) only after review.

[Run creation](../../docs/specification/run-management/start-run.md) · [All models](../../README.md#choose-a-model)
