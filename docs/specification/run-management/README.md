# Run management
[System specification](../README.md)

Start here to add a model, find its outputs or prepare a release. See the [glossary](../../../GLOSSARY.md) for terms and [Architectural decisions](#architectural-decisions) for layout choices.

## What it owns

This capability owns run templates, model indexes, artifact layout and manual publication. The [implementation map](../implementation.md) separates these from conversion, serving and measurement.

## How it behaves

[Create a run](start-run.md) once per base model. Each recipe produces a [separate artifact](artifacts.md). Check its [card](model-card.md) against the [build profile](card-profiles.md) before considering [publication](publication.md).

For [Muse](../../../runs/muse-glimmer-1.5-30b/README.md), follow the run index from source verification through the Spark and Windows comparisons. Prepare the [local package](../../../runs/muse-glimmer-1.5-30b/README.md#local-card) outside the verified trial. Use the [Muse profile](card-profiles.md#muse-glimmer-15-30b-fitq) to check the optional assistant.

## Where to change it

| Change | Start in |
|---|---|
| New run defaults | [Index](../../../templates/run/README.md) and [report](../../../templates/run/REPORT.md) |
| Model details | [Qwen](../../../runs/qwen3.6-35b-distill/README.md), [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/README.md) or [Muse](../../../runs/muse-glimmer-1.5-30b/README.md) |
| Output placement | [Artifact guide](../../../artifacts/README.md) and [ignore rules](../../../.gitignore) |
| Release requirements | [Card checks](model-card.md) and [profiles](card-profiles.md) |

## Source and verification

| Behavior | Implementation | Tests |
|---|---|---|
| [Initialize a run](start-run.md) | `templates/run/` | [Template copy](stories/run.md#test-contract) |
| [Keep weights local](artifacts.md) | `artifacts/` and `.gitignore` | [Output boundaries](stories/run.md#test-contract) |
| [Reproduce Muse](../../../runs/muse-glimmer-1.5-30b/README.md) | [Commands](../../../runs/muse-glimmer-1.5-30b/recipes/) and [report](../../../runs/muse-glimmer-1.5-30b/REPORT.md) | [Run evidence review](stories/run.md#test-contract) |
| [Review a model card](model-card.md) | [Build profiles](card-profiles.md) and recipe writers | [Card preflight](stories/card.md#test-contract) |

## Outcomes to preserve

| Outcome | How to check it | Proving test |
|---|---|---|
| New runs have working links and leave existing runs intact | Copy twice | [Template copy](stories/run.md#test-contract) |
| A build stays local alongside tracked evidence | Check the marker, shards and results | [Output boundaries](stories/run.md#test-contract) |
| A reader can distinguish a Muse estimate from a measured result | Trace the report to commands, resource records and device | [Run evidence review](stories/run.md#test-contract) |
| Each package has one runnable build | Check any dependent assistant against the chosen weights and its own source | [Run evidence review](stories/run.md#test-contract) |
| Reviewers can identify the source and compatible loader | Compare metadata and reject a mismatch | [Card preflight](stories/card.md#test-contract) |

## Surface

| Entry point | Authorization | Side effects | Response |
|---|---|---|---|
| [Guarded copy](start-run.md#flow) | Local contributor with write access | Creates the run tree | Zero on success. Invalid or occupied paths fail before copying. A failed copy can leave partial files. |
| [Artifact and card review](model-card.md) | Local reviewer with build access | Author edits the local card and stages files | Manual pass or stop with missing or inconsistent items. No upload. |
| [Sign-in and identity check](publication.md) | Account holder only | Sign-in may save credentials | Stop on a failed or unexpected identity. |
| [Create model repository](publication.md) | Explicit approval and namespace write access | Creates remote storage | Verify owner and visibility. Resolve collisions before proceeding. |
| [Upload folder or replace card](publication.md) | Explicit approval for the specific update and write access | Writes remote files | Check revision and inventory. Interruption can leave a partial upload. |
| [Group models](publication.md) | Explicit approval and collection access | Changes the remote collection | Inspect each link. Stop on incorrect items. |

## Architectural decisions

- [0200 Group sibling builds by base model](../../adr/0200-run-per-base.md)
- [0201 Copy one portable run template](../../adr/0201-run-template.md)
- [0202 Keep local weights under artifacts](../../adr/0202-local-weights.md)
- [0203 Package one model per artifact](../../adr/0203-model-package.md)
- [0204 Review release metadata before manual publication](../../adr/0204-manual-release.md)

## Topics

- [Start a run](start-run.md) covers the template and model-specific work.
- [Place outputs](artifacts.md) separates tracked evidence from local files.
- [Prepare a model card](model-card.md) checks the package and its claims.
- [Card profiles](card-profiles.md) identify each build, its credits and its limits.
- [Publish manually](publication.md) covers authorization, transfer and recovery.
