# Quantization
[System specification](../README.md)

Use this guide to choose a recipe and check its output. See the [glossary](../../../GLOSSARY.md) for terms.

## What it owns

This capability owns model inspection, weight selection, calibration, packing, checkpoint files and recovery. [Runtime](../runtime/README.md) owns the process guard and serving.

## How it behaves

[Inspect the source](inspection.md) before choosing a recipe. For Qwen choose [dynamic FP8](fp8-dynamic.md) for text or [GEMM](awq-gemm.md) to keep vision weights. For Nemotron Omni use [calibrated INT4](awq-compressed-tensors.md). [Check the files](output.md) before testing responses.

For Muse, [compare BF16 logits](fitq-muse.md#parity) before converting text weights. [Verify and compare the raw and healed builds](fitq-muse.md#build) before selecting a target and pairing the assistant.

## Where to change it

| Change | Start in |
|---|---|
| Qwen inspection, FP8 or GEMM | [Qwen recipes](../../../runs/qwen3.6-35b-distill/recipes) |
| Nemotron inspection, calibration or selection examples | [Nemotron recipes](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes) |
| Muse parity and FITQ trial | [Muse recipes](../../../runs/muse-glimmer-1.5-30b/recipes) |

## Source and verification

| Behavior | Implementation | Tests |
|---|---|---|
| Inspection | [Qwen](../../../runs/qwen3.6-35b-distill/recipes/inspect_modules.py) and [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/inspect_modules.py) | [Inventory checks](stories/inspection.md) |
| Text conversion | [FP8](../../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py) | [FP8 checks](stories/fp8-dynamic.md) |
| Data-free packing | [GEMM](../../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py) | [GEMM checks](stories/awq-gemm.md) |
| Calibrated packing | [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py) | [Calibration checks](stories/awq-compressed-tensors.md) |
| Example weight eligibility | [Classifier](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/_classify.py) | [Classifier tests](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/test_module_classify.py) |
| Muse file and logit comparison | [Pins](../../../runs/muse-glimmer-1.5-30b/recipes/muse_source.json), [parity](../../../runs/muse-glimmer-1.5-30b/recipes/muse_parity.py) | [Parity tests](../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_parity.py) |
| FITQ stages and weight selection | [Builder](../../../runs/muse-glimmer-1.5-30b/recipes/muse_build.py) | [Build tests](../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_build.py) |

## Outcomes to preserve

| Outcome | How to check it | Proving test |
|---|---|---|
| Inspectors expose module structure | Compare names and classes | Manual Qwen and Nemotron inventory |
| Routed experts past layer zero qualify in the helper | Check positive and excluded examples. This does not exercise recipe selection. | `test_should_quantize` |
| FP8 experts stay fused | Compare toy keys and scales | `_selftest` |
| Packed Qwen codes reconstruct sample weights | Measure maximum absolute error | `roundtrip_test` |
| Packed and dense keys coexist | Inspect toy model state | `selftest` |
| Nemotron selection matches expected totals | Check full-model counts | Manual `--dry-run` |
| Shards agree with metadata | Compare keys with the index | Manual [checkpoint inspection](output.md#flow) |
| Muse conversion requires matching logits at all lengths | Compare maximum error, hashes and top tokens | [FITQ-01](stories/fitq-muse.md#test-contract) |
| Raw weights survive healing and comparisons | Check receipts and file hashes, then compare held-out scores | [FITQ-02](stories/fitq-muse.md#test-contract) |

## Surface

| Entry point | Authorization | Side effects | Response |
|---|---|---|---|
| Qwen `inspect_modules.py` | Approved full load and trusted source | May fetch weights and run source code | Prints names or fails on missing input or load error |
| Nemotron `inspect_modules.py` | Approved full load and trusted source | May fetch weights and run source code | Prints inventory or exits nonzero on failure |
| `fp8_dynamic.py --selftest` | Local user | Creates toy tensors | Reports OK or raises |
| `fp8_dynamic.py` | Approved conversion | May fetch model files and writes a checkpoint | Reports output path or stops on input, memory or save errors |
| `awq_gemm.roundtrip_test()` | Local user | Seeds PyTorch and packs a sample | Reports error magnitude or raises |
| `awq_gemm.py` | Approved conversion | Runs roundtrip and writes shards | Reports counts or fails on invalid shapes, input or output |
| `awq_compressed_tensors.py --selftest` | Local user with tokenizer access | May fetch tokenizer and compresses a toy model | Reports OK or raises |
| `awq_compressed_tensors.py --dry-run` | Approved full load and trusted source | Executes source code and loads full model | Prints counts or aborts on mismatch |
| `awq_compressed_tensors.py` | Approved conversion and trusted source | Executes source code, may fetch calibration data and writes files | Reports size or stops on preflight, calibration or save errors |
| `muse_parity.py` | Approved guarded GPU run | Loads source weights and writes fresh evidence | Reports exact parity or exits nonzero |
| `muse_build.py` | Approved guarded GPU run through the requested stage | Writes plans, logs, receipts and requested weights to a trial directory | Reports last completed stage or stops on failed validation or execution |

## Architectural decisions

- [Inspect the loaded model on CPU](../../adr/0300-inspection.md)
- [Match Qwen expert storage to each loader](../../adr/0301-qwen-experts.md)
- [Use dynamic FP8 for Qwen text](../../adr/0302-fp8-precision.md)
- [Convert Qwen FP8 in place](../../adr/0303-fp8-memory.md)
- [Pack Qwen weights with data-free rounding](../../adr/0304-gemm-format.md)
- [Concentrate INT4 on routed experts](../../adr/0305-int4-selection.md)
- [Use symmetric packed groups of 64 for Nemotron](../../adr/0306-nemotron-format.md)
- [Calibrate the inner Nemotron language model](../../adr/0307-nemotron-calibration.md)
- [Cover source and runtime names in dense exceptions](../../adr/0308-nemotron-names.md)
- [Stream checkpoint tensors into shards](../../adr/0309-bounded-output.md)
- [Stage FP8 and Nemotron beside their destinations](../../adr/0310-staging.md)
- [Write Qwen GEMM shards directly into the destination](../../adr/0311-gemm-output.md)
- [Require Muse logit parity and independent weight selection](../../adr/0312-fitq-muse.md)

## Topics

- [Inspect a source model](inspection.md)
- [Convert Qwen text to dynamic FP8](fp8-dynamic.md)
- [Pack Qwen in AutoAWQ GEMM format](awq-gemm.md)
- [Calibrate Nemotron Omni for compressed-tensors](awq-compressed-tensors.md)
- [Verify a checkpoint or recover from a failed save](output.md)
- [Check and compress Muse text weights](fitq-muse.md)
