# Package one model per artifact

Sibling builds can need incompatible loaders and different files. Give each build its own directory, model card and destination repository so its configuration, index and weights travel together. Prefer searchable base and scheme names to help readers identify a build.

Governs [Run management](../specification/run-management/README.md), [Place build outputs](../specification/run-management/artifacts.md), [Prepare a model card](../specification/run-management/model-card.md) and [artifact root](../../artifacts/).
