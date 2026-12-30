# Place build outputs
[Run management](README.md) · [System specification](../README.md)

Choose a destination before conversion. A checkout contains the [output marker](../../../artifacts/README.md). It supplies no local weights.

## Flow

1. Reserve an unused `artifacts/<artifact-name>/` for one build. Prefer `<Base-Model-Hyphenated>-<Scheme-Tag>` so a reader can find the source and scheme. Match the repository name where practical and confirm the exact [release target](card-profiles.md).
2. Keep the source snapshot separate. Pass the destination through the [selected recipe's documented inputs](../quantization/README.md). Check for incomplete output before [preparing the package](model-card.md).
3. Keep the index, recipes, report and compact evidence in `runs/<slug>/`. Use [Evaluation](../evaluation/README.md) for result retention. Check [output boundaries](stories/run.md#test-contract) before staging anything.

## Limits

[Git ignore rules](../../../.gitignore) exclude children of `artifacts/` except its top-level `README.md`. A shard index inside an ignored directory stays ignored. Git can still track a forced addition. Ignore rules neither inspect secrets nor restrict what an uploader reads.

## Decision

[Local weight storage](../../adr/0202-local-weights.md) and [model packaging](../../adr/0203-model-package.md) govern output placement.
