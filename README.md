# DGX Spark Quantization

<a href="https://feanorscode.com/en#models"><img src="docs/images/card.png" alt="Quantization. Big AI in a third of the space." width="100%"></a>

**Shrink large AI models on one DGX Spark and measure what changes.**

[![Recipe checks](https://github.com/FeanorsCodeSL/dgx-spark-quantization/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/FeanorsCodeSL/dgx-spark-quantization/actions/workflows/checks.yml)
[![Latest release](https://img.shields.io/github/v/release/FeanorsCodeSL/dgx-spark-quantization?label=release)](https://github.com/FeanorsCodeSL/dgx-spark-quantization/releases/latest)
[![Apache 2.0 license](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
[![Models on Hugging Face](https://img.shields.io/badge/models-Hugging_Face-f2c04b)](https://huggingface.co/feanors)

Make a smaller version of a model on a single NVIDIA DGX Spark and check how its answers compare with the original. Each report links to the saved measurements.

## Results

| Model | Build | Size | MMLU | Download |
|---|---|---|---|---|
| Nemotron 3 Nano Omni 30B | 4-bit AWQ | 62 → 21 GiB | 71.5% → 69.0% | [Weights](https://huggingface.co/feanors/nemotron-3-nano-omni-30b-a3b-awq) · [Report](runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) |
| Qwen3.6 35B reasoning distill | 8-bit FP8, text only | 67 → 35 GiB | 83.4% → 83.3% | [Weights](https://huggingface.co/feanors/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-FP8-Dynamic) · [Report](runs/qwen3.6-35b-distill/REPORT.md) |
| Qwen3.6 35B reasoning distill | 4-bit AWQ | 67 → 24 GiB | 83.4% → 80.7% | [Weights](https://huggingface.co/feanors/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-AWQ-INT4) · [Report](runs/qwen3.6-35b-distill/REPORT.md) |
| Holo4-27B | Mixed 8-bit and 4-bit, for Basalt | 51 → 25 GiB | Not tested | [Weights](https://huggingface.co/feanors/Holo4-27B-K22-FP8-GPTQ-NVFP4-Basalt) · [Report](runs/holo4-27b/REPORT.md) |

Each row goes from the original 16-bit model to the smaller build. MMLU is a general knowledge test with 14,042 questions. Holo4 was checked with smaller tests instead. Its weights are for non-commercial use only. The reports add mathematics and science scores, error ranges and the limits of each comparison.

## Quick start

1. Pick a model below. Open its comparison to see how much space each build takes and how it scores against the original 16-bit model.
2. To try a local check, open the repository root with Python 3.11 or later and [pytest installed](docs/specification/engineering/README.md#conventions). Run the following command. It checks which Nemotron weights qualify for packing without downloading a model or using a GPU.

   ```bash
   python -B -m pytest -p no:cacheprovider -q runs/nemotron-3-nano-omni-30b-a3b/recipes/test_module_classify.py
   ```

   Expect 63 passing cases. This checks the selection rules only. To check a converted model, [verify its identity and answers](docs/agents/verify.md#fast-per-ticket--per-bug-live-checks).
3. For a full conversion, review the [Python dependencies](requirements.txt), [recipe instructions](docs/specification/quantization/README.md) and [Linux memory guard](docs/specification/runtime/README.md) first. Use a fresh output directory under `artifacts/`.
4. Before sharing changes, run `python scripts/docs/check_knowledge_base.py` from the repository root. Fix any reported broken links or missing documentation.

## Choose a model

| Model | Which recipe fits? | Measured results |
|---|---|---|
| [Nemotron 3 Nano Omni 30B](runs/nemotron-3-nano-omni-30b-a3b/README.md) | Choose calibrated 4-bit AWQ in compressed-tensors format. NVIDIA's NVFP4 build is a comparison point. | [Compare Nemotron builds and media checks](runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) |
| [Qwen3.6 35B reasoning distill](runs/qwen3.6-35b-distill/README.md) | Choose dynamic FP8 for text or 4-bit AWQ-GEMM to retain the vision weights. | [Compare Qwen builds](runs/qwen3.6-35b-distill/REPORT.md) |
| [Holo4-27B](runs/holo4-27b/README.md) | Choose mixed FP8 and NVFP4 to read screenshots on one 32 GB RTX 5090 with Basalt. | [Compare Holo4 with the original and the stock pack](runs/holo4-27b/REPORT.md) |

Use the command for your build. [Nemotron AWQ](docs/specification/quantization/awq-compressed-tensors.md) and [Qwen AWQ](docs/specification/quantization/awq-gemm.md) each need an explicit local source and destination. [Qwen FP8](docs/specification/quantization/fp8-dynamic.md) takes a model ID and cache location.

[Holo4](docs/specification/quantization/holo4-basalt.md) needs the original weights, a drafter, a Basalt checkout and your own calibration examples.

## Map

- [Start a new run or prepare a model card](docs/specification/run-management/README.md)
- [Check text, media and benchmark results](docs/specification/evaluation/README.md)
- [Follow the whole process](docs/specification/README.md) or [find a guide](docs/README.md)
- [Look up a term](GLOSSARY.md) or [read the reasons behind a choice](docs/adr/README.md)
- [Contribute](CONTRIBUTING.md) or [report a vulnerability privately](SECURITY.md)

## Credits and license

[Fëanor's Code](https://feanorscode.com), a software studio in Alicante, Spain, maintains these recipes. The [Apache 2.0 license](LICENSE) covers the repository code. See the [model and software credits](docs/specification/references.md) and check the [license and attribution for your build](docs/specification/run-management/card-profiles.md) before sharing weights.
