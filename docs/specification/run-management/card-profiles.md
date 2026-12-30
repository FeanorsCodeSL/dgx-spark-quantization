# Card profiles
[Run management](README.md) · [System specification](../README.md)

Use these local reference values to review [a model card](model-card.md). Each profile supplies the YAML header, build identity, attribution and limits to carry into the release. A citation identifies a target. It gives no proof of availability or rights.

## Flow

1. Match the build to its recipe and open the cited base model for provenance. Use the full target in the citation for the release link.
2. Compare the header and loader with the selected profile. Compare shard counts against the actual index. The counts here describe reference cards only.
3. Include the relevant lineage, usage checks and project credits. Follow [Quantization](../quantization/README.md) for tensor selection, [Runtime](../runtime/README.md) for serving and [Evaluation](../evaluation/README.md) for verification. Keep example loader settings separate from measured configurations. Use the linked reports for actual task settings, including MMLU shot counts.

## Qwen lineage

Both cards identify [lordx64](https://huggingface.co/lordx64) as the author of the [reasoning distill](https://huggingface.co/lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled). Credit the [Qwen team](https://huggingface.co/Qwen) for [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and Qwen3.5-MoE. Cite both sources alongside the build. The cards describe Apache-2.0 weights and attribute training traces to Anthropic's Claude Opus 4.7 API. Review the [Anthropic usage policy](https://www.anthropic.com/legal/usage-policy) for the intended deployment, especially commercial use or model training. Flag potential safety and style effects of reasoning distillation. Make no additional alignment claims.

Both builds declare `Qwen3_5MoeForConditionalGeneration`. Check `processor_config.json` even for text-only loading. If missing, verify it against the exact base snapshot before supplying it. The [Qwen report](../../../runs/qwen3.6-35b-distill/REPORT.md) owns the text comparison. A single seed and a 4,096-token setup leave long-context behavior, batch scaling, vision quality and variation across seeds unmeasured.

### Qwen FP8 Dynamic

[Model repository](https://huggingface.co/feanors/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-FP8-Dynamic)

```yaml
---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- qwen3
- qwen3_5_moe
- mixture-of-experts
- moe
- reasoning
- distillation
- claude-distill
- fp8
- compressed-tensors
- quantization
- vllm
base_model: lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled
base_model_relation: quantized
quantized_by: feanors
inference: false
---
```

The [FP8 writer](../../../runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py) targets `compressed-tensors` / `float-quantized` W8A8 with fused `language_model.` experts, E4M3 weights, FP32 channel scales and dynamic per-token activations. It uses no calibration. The text-only build omits vision and the multi-token prediction head to fit memory. Rule out image input and speculative decoding with that head. Direct readers who need vision to [Qwen AWQ](#qwen-awq-int4).

The card lists nine shards and `generation_config.json`. Its example uses `--quantization compressed-tensors --kv-cache-dtype fp8_e4m3 --enforce-eager --max-model-len 8192 --gpu-memory-utilization 0.85 --reasoning-parser qwen3`. For the chat probe, use the actual served ID. The largest prime below 100 is 97. Inspect the visible answer even when a reasoning block appears.

Credit [compressed-tensors](https://github.com/vllm-project/compressed-tensors) for the format and validator and [llmcompressor](https://github.com/vllm-project/llm-compressor) for the `FP8_DYNAMIC` reference scheme. Distinguish the custom in-place writer from the reference implementation.

```bibtex
@misc{qwen36_distill_claude47_fp8_dynamic_2026,
  title  = {Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled --- FP8 W8A8 Dynamic (text-only)},
  author = {feanors (FeanorsCode)},
  year   = {2026},
  url    = {https://huggingface.co/feanors/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-FP8-Dynamic},
  note   = {compressed-tensors FP8 dynamic quantization of lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled, text-only}
}
```

### Qwen AWQ INT4

[Model repository](https://huggingface.co/feanors/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-AWQ-INT4)

```yaml
---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- qwen3
- qwen3_5_moe
- mixture-of-experts
- moe
- multimodal
- vision-language
- reasoning
- distillation
- claude-distill
- awq
- int4
- quantization
- vllm
base_model: lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled
base_model_relation: quantized
quantized_by: feanors
inference: false
---
```

The [GEMM writer](../../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py) performs data-free round-to-nearest (RTN) on routed experts. AWQ describes the AutoAWQ GEMM format and `moe_wna16` loader path. There is no activation-aware calibration. Check asymmetric W4A16, group size 128, zero points and separate expert projections. The vision stack and multi-token prediction head remain dense. Flag unmeasured vision-language interactions and possible degradation on low-resource or unfamiliar inputs. Link [Qwen FP8](#qwen-fp8-dynamic) for the text alternative.

The card lists six shards. Its example uses `--quantization awq --dtype float16 --gpu-memory-utilization 0.8 --max-model-len 4096 --served-model-name qwen3.6-awq`. Use chat completions for media. Credit [casper-hansen's AutoAWQ](https://github.com/casper-hansen/AutoAWQ) for the packing layout and [QuantTrio](https://huggingface.co/QuantTrio/Qwen3.6-35B-A3B-AWQ) for the reference exclusions and expert layout. Cite [Lin et al.](https://arxiv.org/abs/2306.00978) for the AWQ method.

```bibtex
@misc{qwen36_distill_claude47_awq_int4_2026,
  title  = {Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled --- AWQ-INT4 (W4A16, multimodal, RTN-packed-AWQ-format)},
  author = {feanors (FeanorsCode)},
  year   = {2026},
  url    = {https://huggingface.co/feanors/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-AWQ-INT4},
  note   = {Data-free RTN INT4 quantization of lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled, packed in AutoAWQ GEMM format for vLLM compatibility}
}

  @article{Lin2023AWQ,
    title  = {AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration},
    author = {Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and
              Chen, Wei-Ming and Wang, Wei-Chen and Xiao, Guangxuan and
              Dang, Xingyu and Gan, Chuang and Han, Song},
    journal= {arXiv preprint arXiv:2306.00978},
    year   = {2023}
  }
```

## Nemotron Omni AWQ INT4

[Model repository](https://huggingface.co/feanors/nemotron-3-nano-omni-30b-a3b-awq)

```yaml
---
license: other
language:
- en
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- nemotron
- nemotron-h
- mixture-of-experts
- moe
- mamba
- multimodal
- vision-language
- audio-language
- reasoning
- awq
- int4
- compressed-tensors
- quantization
- vllm
base_model: nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16
base_model_relation: quantized
quantized_by: feanors
inference: false
---
```

Credit [NVIDIA](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) for NemotronH with Mamba2, Transformer attention, mixture of experts, CRADIO v2-H vision and Parakeet-style audio. The card attributes improvements to Qwen3-VL-30B-A3B-Instruct, Qwen3.5-122B-A10B, Qwen3.5-397B-A17B, Qwen2.5-VL-72B-Instruct and gpt-oss-120b. Verify those credits against the base.

Review the [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), NVIDIA Trustworthy AI terms, commercial use conditions and third-party notices. Check the package for a `NOTICE` containing `Licensed by NVIDIA Corporation under the NVIDIA Open Model License`. The writer does not create that file.

The [Nemotron writer](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py) uses [llm-compressor](https://github.com/vllm-project/llm-compressor) and [compressed-tensors](https://github.com/vllm-project/compressed-tensors) for calibrated W4A16 with symmetric groups of 64. Use `pack-quantized` for routed `up_proj` and `down_proj`. An AutoAWQ GEMM loader expects a different format. Keep the dense media stack, `preprocessor_config.json` and reviewed source Python modules for `NemotronH_Nano_Omni_Reasoning_V3` with `trust_remote_code=True`.

The card lists six shards under local folder `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-AWQ-INT4`. Its example uses `nemotron-omni-awq-ct`, `--reasoning-parser nemotron_v3`, FP8 E4M3 cache, length 4096, utilization 0.55 and video at 2 fps, 256 frames and pruning rate 0.5. Restrict local media access to approved fixtures. Keep test downloads out of the release.

Link the [Nemotron report](../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) for the BF16 memory constraint, NVFP4 comparison and audio dependency difference. Disclose the `av` and `soundfile` setup. Check visible content before counting an image answer. A pass in the probe can come from reasoning alone. Review GSM8K null-content warnings and samples before making strict-answer claims.

```bibtex
@misc{feanorscode_nemotron3_nano_omni_awq_int4_2026,
  title        = {Nemotron-3-Nano-Omni-30B-A3B-Reasoning AWQ-INT4},
  author       = {FeanorsCode},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/feanors/nemotron-3-nano-omni-30b-a3b-awq}},
  note         = {AWQ W4A16 compressed-tensors quantization of NVIDIA Nemotron 3 Nano Omni}
}
```

## Muse Glimmer 1.5 30B FITQ

Use this profile for [local preparation only](../../../runs/muse-glimmer-1.5-30b/README.md#local-card). Cite [Meta’s original model, assistant and usage policy](../../../runs/muse-glimmer-1.5-30b/README.md#identify-the-source), the [conversion recipe](../quantization/fitq-muse.md), the [Lightning runtime](../runtime/fitq-muse.md) and the [report](../../../runs/muse-glimmer-1.5-30b/REPORT.md).

```yaml
---
license: apache-2.0
pipeline_tag: text-generation
tags:
- muse-glimmer
- fitq
- quantization
- text-only
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
quantized_by: feanors
inference: false
---
```

Credit Meta for the model and optional assistant, Morrowmake for FITQ, HDLab for Lightning and FeanorsCode for the run recipe. Cite the [pilot datasets and scorer](../evaluation/fitq-muse.md#scoring-environment) separately from the [benchmark harness](../evaluation/fitq-muse.md#score-multiple-choice) and [desktop speed test](../../../runs/muse-glimmer-1.5-30b/REPORT.md#single-request-speed).

1. Keep [one runnable build per artifact](../../adr/0203-model-package.md). Stage the tuned text model (`healed`) at the package root with its manifest, tokenizer, configuration, index and shards. Keep the raw build separate. Describe the compatible FITQ 2.0 loader and the omission of vision in the card body.
2. If included, place the dependent DFlash2 accelerator in `dflash2/`. Require the [exact target and assistant digests](../../../runs/muse-glimmer-1.5-30b/README.md#compare-on-windows). Compare each component with its own verified file inventory, license, notices and usage policy. Preserve the required attribution and terms for each.
3. Record the [FITQ commit, budget and each component’s source revision, directory size and weight digest](../../../runs/muse-glimmer-1.5-30b/results/build.json). Distinguish the Spark and RTX 5090 settings for embeddings, cache, context and memory. Include the [evidence limits](../../../runs/muse-glimmer-1.5-30b/REPORT.md#interpretation). Stop on any missing proof in the [card review](model-card.md).

## Limits

Credit [FeanorsCode](https://feanorscode.com) for quantization and [FeanorsCodeSL/dgx-spark-quantization](https://github.com/FeanorsCodeSL/dgx-spark-quantization) for the [Apache-2.0 code](../../../LICENSE). Distinguish the code license from weight terms. For Qwen and Nemotron credit [vLLM](https://github.com/vllm-project/vllm), [eugr's DGX Spark image](https://github.com/eugr/spark-vllm-docker) and [EleutherAI's evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness). Credit [Hugging Face](https://huggingface.co) for Transformers, safetensors and the Hub, and [PyTorch](https://pytorch.org) for tensor operations. Identify the NVIDIA DGX Spark hardware without implying NVIDIA affiliation.

The Qwen cards list Apache-2.0 for the vLLM and Hugging Face tools, MIT for AutoAWQ, the container project and evaluation harness, and BSD-3-Clause for PyTorch. Verify component licenses for the actual files included. Avoid patent assurances or production guarantees.

## Decision

[Review release metadata](../../adr/0204-manual-release.md) governs these profiles.
