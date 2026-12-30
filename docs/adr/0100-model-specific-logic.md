# Keep model-specific logic in its run

Launchers work across base models, while packing and naming depend on the architecture. Keep recipes with the model and wait for three runs to demonstrate the same behavior before extracting a helper. Generalizing from a single recipe creates branches that other models may never need.

Governs [Engineering](../specification/engineering/README.md), [tools](../../tools/), [guides](../README.md) and [model runs](../../runs/).
