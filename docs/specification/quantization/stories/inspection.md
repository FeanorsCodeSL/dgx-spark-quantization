# Check the source structure
[Quantization](../README.md) · [User stories](../../stories.md)

Use these criteria to verify the [documented procedure](../inspection.md).

## User Stories

### Inspect a source model

#### INSPECT-01 — Check the source structure

**Story.** As a model builder, I want to see how the model groups its weights, so that I can recognize which parts a conversion might miss.

- **AC1:** Given a reviewed Qwen source, when I inspect it, then I see a linear layer count and names for matching modules.
- **AC2:** Given a reviewed Nemotron source, when I inspect it, then I can see the shapes of individual expert weights and identify the media components.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| INSPECT-01 | AC1 | Manual [Qwen inventory](../inspection.md#flow) with exit zero and both output sections. |
| INSPECT-01 | AC2 | Manual [Nemotron inventory](../inspection.md#flow) against the linked evidence. This proves structure only. |
