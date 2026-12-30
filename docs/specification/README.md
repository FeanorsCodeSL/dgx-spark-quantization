# System specification

Follow a model from its source weights to a measured comparison. Use the [glossary](../../GLOSSARY.md) for terms and [decision records](../adr/README.md) for design choices.

## Journeys

### Create a build

1. [Prepare a recipe environment](engineering/README.md#conventions).
2. [Choose a model](../../README.md#choose-a-model) or [start a new run](run-management/start-run.md). Reserve a [fresh artifact directory](run-management/artifacts.md).
3. Review the [memory guard](runtime/memory-guard.md) before inspecting or converting large models.
4. Use [Quantization](quantization/README.md) to inspect the model, select a recipe and write the checkpoint.

### Compare and prepare a release

1. [Select the loader settings](runtime/model-arguments.md) and [start the service](runtime/serving.md).
2. [Check identity and visible answers](evaluation/text.md). For Nemotron, [check media](evaluation/media.md) separately.
3. [Run each task](evaluation/benchmark.md) and [compare the results](evaluation/results.md) against the original model.
4. [Prepare the card](run-management/model-card.md) and [review publication requirements](run-management/publication.md).

## Capabilities

| Capability | Owns |
|---|---|
| [Engineering](engineering/README.md) | Repository conventions, dependency setup, checks and review triggers |
| [Run management](run-management/README.md) | Starting a run, artifact placement, model cards and manual release preparation |
| [Quantization](quantization/README.md) | Inspecting models, tensor selection, calibration, packing, serialization and recovery |
| [Runtime](runtime/README.md) | Enforcing process limits and starting the serving container |
| [Evaluation](evaluation/README.md) | Text and media probes, benchmark execution, baseline comparisons and retained evidence |

## Maps

- [Implementation map](implementation.md) for source ownership
- [References](references.md) for supporting material
- [User stories](stories.md) for the contract of each feature
