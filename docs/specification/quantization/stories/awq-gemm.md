# Pack Qwen while keeping vision weights
[Quantization](../README.md) · [User stories](../../stories.md)

Use these criteria to verify the [documented procedure](../awq-gemm.md).

## User Stories

### Pack Qwen in AutoAWQ GEMM format

#### GEMM-01 — Pack Qwen while keeping vision weights

**Story.** As a model builder, I want to make a smaller Qwen build from local files, so that I can retain the vision weights without collecting examples.

- **AC1:** Given a sample matrix, when I run the packing check alone, then I can tell if unpacking reproduces the weights within tolerance.
- **AC2:** Given a local snapshot with vision weights, when I complete conversion, then I get separate packed expert projections and unchanged vision weights.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| GEMM-01 | AC1 | `awq_gemm.roundtrip_test` via the [import procedure](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks). |
| GEMM-01 | AC2 | Manual [GEMM conversion](../awq-gemm.md#flow) and [checkpoint inspection](../output.md#flow). Compare vision tensors to source. This does not prove image quality. |
