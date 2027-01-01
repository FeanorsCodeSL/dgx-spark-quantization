# Quantization
[System specification](../README.md)

Use this guide to choose a recipe and check its output. See the [glossary](../../../GLOSSARY.md) for terms.

## What it owns

This capability owns model inspection, weight selection, calibration, packing, checkpoint files and recovery. [Runtime](../runtime/README.md) owns the process guard and serving.

## How it behaves

[Inspect the source](inspection.md) before choosing a recipe. For Qwen choose [dynamic FP8](fp8-dynamic.md) for text or [GEMM](awq-gemm.md) to keep vision weights. For Nemotron Omni use [calibrated INT4](awq-compressed-tensors.md). For Holo4 use [mixed FP8 and NVFP4](holo4-basalt.md), which needs Basalt and your own records. [Check the files](output.md) before testing responses.

## Where to change it

| Change | Start in |
|---|---|
| Qwen inspection, FP8 or GEMM | [Qwen recipes](../../../runs/qwen3.6-35b-distill/recipes) |
| Nemotron inspection, calibration or selection examples | [Nemotron recipes](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes) |
| Holo4 ranking, conversion or packing | [Holo4 recipes](../../../runs/holo4-27b/recipes) |

## Source and verification

| Behavior | Implementation | Tests |
|---|---|---|
| Inspection | [Qwen](../../../runs/qwen3.6-35b-distill/recipes/inspect_modules.py) and [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/inspect_modules.py) | [Inventory checks](stories/inspection.md) |
| Text conversion | [FP8](../../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py) | [FP8 checks](stories/fp8-dynamic.md) |
| Data-free packing | [GEMM](../../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py) | [GEMM checks](stories/awq-gemm.md) |
| Calibrated packing | [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py) | [Calibration checks](stories/awq-compressed-tensors.md) |
| Example weight eligibility | [Classifier](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/_classify.py) | [Classifier tests](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/test_module_classify.py) |
| Mixed-precision conversion | [Ranking](../../../runs/holo4-27b/recipes/holo4_sensitivity.py), [conversion](../../../runs/holo4-27b/recipes/holo4_quantize.py) and [packing](../../../runs/holo4-27b/recipes/holo4_pack_basalt.py) | [Holo4 checks](stories/holo4-basalt.md) |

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
| The saved Holo4 measurements lead to the published layer choice | Rank the layers again | [HOLO-01](stories/holo4-basalt.md#test-contract) |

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
| `holo4_parity.py` | Approved GPU run | Loads the source and writes a report | Prints `PARITY_OK` or raises on a bad shard or output |
| `holo4_sensitivity.py` | Approved GPU run | Loads the source and writes one file per layer range | Prints `SENSITIVITY_DONE` or raises |
| `holo4_quantize.py` | Approved conversion | Writes a checkpoint and overwrites shards of the same name | Prints `QUANT_DONE` or raises on invalid codes |
| `holo4_pack_basalt.py` | Local user with the checkpoint, drafter and Basalt checkout | Runs Basalt's converter and writes one file. `--force` replaces an existing file. | Prints `PACK_VERIFIED` or stops with `PACK_ERROR` |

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
- [Keep the most sensitive Holo4 layers at 8 bits](../../adr/0313-holo4-mixed-precision.md)

## Topics

- [Inspect a source model](inspection.md)
- [Convert Qwen text to dynamic FP8](fp8-dynamic.md)
- [Pack Qwen in AutoAWQ GEMM format](awq-gemm.md)
- [Calibrate Nemotron Omni for compressed-tensors](awq-compressed-tensors.md)
- [Convert Holo4-27B for Basalt](holo4-basalt.md)
- [Verify a checkpoint or recover from a failed save](output.md)
