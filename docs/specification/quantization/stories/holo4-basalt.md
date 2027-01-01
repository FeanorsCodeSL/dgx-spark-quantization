# Build a mixed-precision Holo4 pack
[Quantization](../README.md) · [User stories](../../stories.md)

Use these criteria to verify the [documented procedure](../holo4-basalt.md).

## User Stories

### Convert Holo4-27B for Basalt

#### HOLO-01 — Spend extra bits where they help most

**Story.** As a model builder, I want to keep only the most sensitive layers at 8 bits, so that the model stays close to the original and still fits on one graphics card.

- **AC1:** Given the saved layer measurements, when I rank the layers, then I get the same 22 layers as the published build.
- **AC2:** Given the original model and my own examples, when I complete the conversion, then I get one file with the model, its vision weights and its drafter.
- **AC3:** Given a downloaded pack, when I check its fingerprint, then I can tell which build it is.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| HOLO-01 | AC1 | Run the [ranking command](../holo4-basalt.md#flow) and compare with `k22.fp8_mlp_layers` in [build.json](../../../../runs/holo4-27b/results/build.json). Repeat with 28 for `k28`. |
| HOLO-01 | AC2 | Manual [conversion and packing](../holo4-basalt.md#flow). Require both completion lines and the listed tensor counts. Serving needs separate proof. |
| HOLO-01 | AC3 | Compare the SHA-256 of the file with the [pack index](../../../../runs/holo4-27b/README.md#identify-a-pack). |
