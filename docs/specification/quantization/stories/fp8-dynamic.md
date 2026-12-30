# Build a text checkpoint
[Quantization](../README.md) · [User stories](../../stories.md)

Use these criteria to verify the [documented procedure](../fp8-dynamic.md).

## User Stories

### Convert Qwen text to dynamic FP8

#### FP-01 — Build a text checkpoint

**Story.** As a model builder, I want to reduce Qwen text weights without collecting prompts, so that I can use the model for text generation.

- **AC1:** Given the sample weights, when I run the small check, then I can tell whether expert weights stay grouped and can be reconstructed within its tolerance.
- **AC2:** Given a compatible source and a fresh destination, when I complete the conversion, then I get a text checkpoint without vision weights.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| FP-01 | AC1 | `fp8_dynamic._selftest` via the [recipe checks](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks). |
| FP-01 | AC2 | Manual [FP8 conversion](../fp8-dynamic.md#flow) and [checkpoint inspection](../output.md#flow). Serving needs separate proof. |
