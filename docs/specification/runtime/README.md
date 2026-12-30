# Runtime
[System specification](../README.md)

Read this guide before you run a memory-intensive command or start a model server. See the [glossary](../../../GLOSSARY.md) for terms and [Architectural decisions](#architectural-decisions) for the choices behind the wrappers.

## What it owns

Runtime owns the process limits and container launch settings in [tools](../../../tools/) and the [Muse Lightning launch](fitq-muse.md). [Quantization](../quantization/README.md) selects the weights and writes the artifact. [Evaluation](../evaluation/README.md) tests the running server and records results.

## How it behaves

1. Put the inspection or conversion command behind the [memory guard](memory-guard.md). Verify the limits inside the scope before loading weights.
2. Select the matching [model arguments](model-arguments.md) and follow the [serving procedure](serving.md) for one build at a time. Check its identity and visible answers before benchmarking.
3. For Muse on Linux, use [Lightning](fitq-muse.md) under the guard. Match the launch to the listener, replay tool results and measure retrieval at each context length.
4. For likelihoods of specific tokens, [stage a separate Muse scoring service](fitq-muse.md#score-raw-prefixes). Check the full distribution against the ordinary service and an independent calculation before evaluation.

## Where to change it

| Change | Start in |
|---|---|
| Scope selection and resource limits | [Guard](../../../tools/run_under_memcap.sh) |
| Image, project mount, caches and vLLM arguments | [Launcher](../../../tools/serve_vllm_docker.sh) |
| Muse profile, embedding placement, draft and context | [Muse launcher](../../../runs/muse-glimmer-1.5-30b/recipes/muse_serve.py) |
| Raw Muse token requests and score export | [Scoring adapter](../../../runs/muse-glimmer-1.5-30b/recipes/muse_score_runtime.py) |

## Source and verification

| Behavior | Implementation | Tests |
|---|---|---|
| [Guarded process](memory-guard.md) | `tools/run_under_memcap.sh` | [Memory guard contract](stories/memory-guard.md#test-contract) |
| [Foreground service](serving.md) | `tools/serve_vllm_docker.sh` | [Serving contract](stories/serving.md#test-contract) |
| [Muse launch and probes](fitq-muse.md) | [Launch](../../../runs/muse-glimmer-1.5-30b/recipes/muse_serve.py) and [probe](../../../runs/muse-glimmer-1.5-30b/recipes/muse_probe.py) | [Muse contract](stories/fitq-muse.md#test-contract) |
| [Muse next-token probabilities](fitq-muse.md#score-raw-prefixes) | `stage` and `MuseScorer` in `muse_score_runtime.py` | [Scoring tests](../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_score_runtime.py) and [live checks](fitq-muse.md#check-scoring) |

## Outcomes to preserve

| Outcome | How to check it | Proving test |
|---|---|---|
| Neither wrapper starts work with no arguments | Check usage and exit status in the [playbook](../../agents/verify.md#fast-per-ticket--per-bug-live-checks). | Missing arguments |
| A missing launcher blocks the guarded command | [Pass a harmless command](memory-guard.md#check-refusal) on a host without systemd-run. | Missing systemd-run |
| A guarded process sees all four requested limits | [Read the live scope](memory-guard.md#check-the-scope) from inside the command. | Scope limits |
| The expected service answers on loopback and stops after the check | Follow [setup and teardown](../../agents/verify.md#prerequisites-and-environment-setupteardown) and [check the replies](../../agents/verify.md#fast-per-ticket--per-bug-live-checks). | Served identity, four prompts and teardown |
| A Muse run identifies the checkpoint and distinguishes a simulated memory limit from a hardware result | Inspect the [launch and probe evidence](fitq-muse.md#read-the-evidence). | [Identity, placement, tools and retrieval](stories/fitq-muse.md#test-contract) |
| Every requested token has a score, even outside the most likely choices. Invalid measurements stop the run. | Compare the raw prefix length, greedy token and probabilities. Test missing and mismatched snapshots. | [MUSE-02](stories/fitq-muse.md#test-contract) |

## Surface

| Entry point | Authorization | Side effects | Response |
|---|---|---|---|
| `bash tools/run_under_memcap.sh <command> [args...]` | Permission to create a user scope or to run the command via `sudo`. Get explicit approval for full conversion. | Requests a transient scope and runs the supplied command with its own side effects. | Usage on stderr and exit 2 without a command. Exit 1 without `systemd-run`. Otherwise the selected launcher takes over. |
| `bash tools/serve_vllm_docker.sh <model-path-or-hf-id> [vllm args...]` | Authorized Docker and GPU access on an idle host. Review image and model code first. | Shares host networking, IPC and all GPUs, mounts the project writable, can download files and starts a listener. | Usage on stderr and exit 2 without a model argument. Otherwise Docker runs in the foreground and determines the exit status. |
| [`muse_serve.py`](fitq-muse.md#launch-one-build) | Idle Linux GPU, reviewed local build, memory guard and a free loopback port | Verifies the selected files, writes fresh launch JSON and replaces itself with Lightning. | Usage exits 2, validation failures exit 1, then Lightning controls the foreground process. |
| [Muse behavior checks](../evaluation/README.md#surface) | See [Evaluation](../evaluation/README.md#surface). | Uses the running Muse slot. | [Probe results](fitq-muse.md#read-the-evidence) |
| [`muse_score_runtime.py --lightning DIR --stage NEW_DIR`](fitq-muse.md#score-raw-prefixes) | Local access to the pinned checkout and a writable parent | Exports and patches a separate source tree. | Prints the path on success, exits 1 on staging failure or 2 for usage. |
| [`MuseScorer.score(prefix, targets)`](fitq-muse.md#score-raw-prefixes) | One client, one local scoring service and shared access to a private per-run directory | Sends one loopback completion and consumes its transient score file. | Returns requested natural log probabilities and the greedy token ID or raises on failure. |

## Architectural decisions

- [Limit memory inside a systemd scope](../../adr/0400-process-limits.md)
- [Choose the scope manager before launch](../../adr/0401-scope-manager.md)
- [Pin the serving image for Nemotron](../../adr/0402-serving-image.md)
- [Share host resources and the project tree](../../adr/0403-container-access.md)
- [Allow model code at startup](../../adr/0404-model-code.md)
- [Check service identity before evaluation](../../adr/0405-served-identity.md)
- [Measure Muse with one Lightning renderer](../../adr/0406-fitq-muse.md)
- [Export the complete Muse next-token distribution](../../adr/0407-muse-scoring.md)

## Topics

- [Memory guard](memory-guard.md) covers scope selection, limits and failure checks.
- [Serving](serving.md) covers startup, validation and shutdown.
- [Model arguments](model-arguments.md) pairs each model with its launcher options and loader checks.
- [Muse](fitq-muse.md) covers BF16, FITQ, the optional paired assistant, probes and raw token scoring.
