# <MODEL_NAME> model run

Use this index to choose a recipe for `<SOURCE_ID>` at revision `<REVISION>` and to find its [measured comparison](REPORT.md).

## Identify the source

| Property | Value |
|---|---|
| Source and licensing | <SOURCE_LINK_AND_LICENSE_REFERENCE> |
| Architecture and custom code | <WRAPPER_AND_MODEL_CLASSES> |
| Total and active parameters | <PARAMETER_COUNTS> |
| Attention, expert routing, context and positions | <CONFIGURATION> |
| Media encoders and auxiliary heads | <COMPONENTS_AND_LIMITS> |
| Hardware and operating system | <RUN_ENVIRONMENT> |

## Reproduce a build

1. [Prepare the environment](../../docs/specification/engineering/README.md#conventions), [check memory limits](../../docs/specification/runtime/memory-guard.md) and [inspect the source](../../docs/specification/quantization/inspection.md).
2. Pick the matching [recipe](recipes/) and [conversion guide](../../docs/specification/quantization/README.md). Replace the row below with a link to each actual recipe and its model-specific requirements.
3. [Check the output](../../docs/specification/quantization/output.md) and compare the [results](results/) using the [report](REPORT.md). Follow [card review](../../docs/specification/run-management/model-card.md) for a release.

| Build | Recipe and inputs | Retained features and loader constraints |
|---|---|---|
| <BUILD> | <RECIPE_AND_INPUTS> | <FEATURES_AND_LIMITS> |

[Run creation](../../docs/specification/run-management/start-run.md) · [All models](../../README.md#choose-a-model)
