# Check and convert Nemotron Omni
[Quantization](../README.md) · [User stories](../../stories.md)

Use these criteria to verify the [documented procedure](../awq-compressed-tensors.md).

## User Stories

### Calibrate Nemotron Omni for compressed-tensors

#### CT-01 — Check and convert Nemotron Omni

**Story.** As a model builder, I want to check which experts the recipe selects before calibration, so that I can catch an unexpected selection before spending time on the full run.

- **AC1:** Given the small example model, when I run the self-test, then I can see whether it packs selected layers and leaves sampled exceptions untouched.
- **AC2:** Given the full model, when I run the preview, then I see selection counts and examples without writing a checkpoint.
- **AC3:** Given a matching snapshot and calibration data, when I complete conversion, then I get packed experts alongside the original vision and audio weights.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| CT-01 | AC1 | `awq_compressed_tensors.selftest` via the [recipe checks](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks). In-memory Llama keys only. |
| CT-01 | AC2 | Manual [Nemotron dry run](../awq-compressed-tensors.md#flow). Check exit, counts and output directory. |
| CT-01 | AC3 | Manual [calibrated conversion](../awq-compressed-tensors.md#flow) and [checkpoint inspection](../output.md#flow). Compare media tensors to source. Check inference separately. |
