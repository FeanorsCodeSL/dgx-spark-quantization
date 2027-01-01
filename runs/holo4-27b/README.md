# Holo4-27B model run

Use this run to build, identify or compare the Holo4-27B packs for Basalt. K22 keeps the 22 most sensitive MLP layers at 8 bits and calibrates the other 42 at 4 bits. The [report](REPORT.md) compares it with the original model and the stock 4-bit pack.

## Identify the source

| Property | Value |
|---|---|
| Source | [Hcompany/Holo4-27B](https://huggingface.co/Hcompany/Holo4-27B) at `4de03cfeee1d930b616bfd4817570293f29ad8b9`, built on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| License | CC BY-NC 4.0, non-commercial use only. It also applies to every build of these weights. |
| Architecture | `Qwen3_5ForConditionalGeneration`, 64 dense layers mixing full and linear attention, text and images. No model-supplied Python runs. |
| Stored weights | 1,184 BF16 tensors in 18 shards, 54,713,457,120 bytes. The checkpoint has no multi-token prediction tensors. |
| Drafter | [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) at `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`, Apache-2.0 |
| Conversion hosts | Three DGX Sparks (NVIDIA GB10, Linux). Each measured about a third of the layers. Each later stage ran on one Spark. |

## Identify a pack

Each pack is one model file for Basalt. Stock NVFP4 is the reference for separate comparisons with K22 and K28.

| Pack | Reference filename | Bytes | Served model ID | File SHA-256 |
|---|---|---:|---|---|
| Stock NVFP4 | `Holo4-27B-NVFP4.basalt` | 24,305,718,254 | `holo4-stock` | `1dfa3117491fb7489accaa78646273412ea5e50ba6318cfdabcc25438aeeecd9` |
| K22 | `Holo4-27B-K22-FP8-GPTQ-NVFP4.basalt` | 26,428,045,155 | `holo4-k22` | `f5ebbfc8066b9c1c62cc7b36c1cc852f03c80265f8a287bccb8140665f4c3f07` |
| K28 | `Holo4-27B-K28-FP8-GPTQ-NVFP4.basalt` | 27,130,590,997 | `holo4-k28` | `4872019e040d76de9212da9b2ad610d041102cd5049b9b94b24ab521f61a25a1` |

The SHA-256 digest identifies the exact file contents even if the filename changes. Use Basalt 0.12.0 on one NVIDIA GeForce RTX 5090. The executable SHA-256 is `71fd53d5ac831b597d670aa6fe91fd0760f8335c639d7f27a5afc88a16fcd844`. Check the file hashes and runtime version before serving. Each fresh server must advertise only its assigned ID and return it with each response.

[K22](https://huggingface.co/feanors/Holo4-27B-K22-FP8-GPTQ-NVFP4-Basalt) and the [stock pack](https://huggingface.co/ajgazin/Holo4-27B-NVFP4-Basalt) are public. K28 is an unpublished comparison build.

## Reproduce a build

Follow the [Holo4 conversion guide](../../docs/specification/quantization/holo4-basalt.md) from the repository root. It covers the source check, layer ranking, calibration and packing. [Measure the drift](../../docs/specification/evaluation/drift.md) before packing.

| Build | MLP layers at 8 bits | Recorded settings |
|---|---|---|
| K22 | 30–50 and 53 | `k22` in [build.json](results/build.json) |
| K28 | 27–54 | `k28` in [build.json](results/build.json) |

The calibration and test records are **not included**. Part of them contains the prompts and tool definitions of a private application. Supply records in the [documented format](../../docs/specification/quantization/holo4-basalt.md#records). Different records produce different weights, so a rebuild cannot match the published SHA-256.

[Saved measurements](results/) · [Card profile](../../docs/specification/run-management/card-profiles.md#holo4-27b-k22) · [Run creation](../../docs/specification/run-management/start-run.md) · [All models](../../README.md#choose-a-model)
