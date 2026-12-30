# Choose the vLLM arguments for one build
[Runtime](README.md) · [System specification](../README.md)

Use these settings with the [local serving procedure](serving.md) for a text comparison. The wrappers supply none of the model-specific flags. The [Qwen report](../../../runs/qwen3.6-35b-distill/REPORT.md) and [Nemotron report](../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) own the measured conditions and scores.

## Flow

1. Select one row. Set `model` to the absolute path of the local build or reviewed source snapshot, `served` to the exact name, `parser` to the reasoning parser and `fraction` to the allocation fraction. For the Qwen comparison image use `export VLLM_IMAGE=ghcr.io/spark-arena/dgx-vllm-eugr-nightly-tf5:20260415` in the launch environment. Use the [launcher default](serving.md#limits) for Nemotron. Check for inherited overrides.
2. Run the Bash command below from the repository root after [preparation](../../agents/verify.md#prerequisites-and-environment-setupteardown). The FP8 build selects compressed-tensors explicitly. The other rows rely on the model configuration.
3. Return to the [readiness and shutdown steps](serving.md#flow). Keep the cache precision and context length fixed across the builds in one comparison.

| Model directory or source snapshot | `served` | `parser` | `fraction` |
|---|---|---|---|
| `artifacts/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-FP8-Dynamic` | `qwen3.6-fp8` | `qwen3` | `0.85` |
| `artifacts/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-AWQ-INT4` | `qwen3.6-awq-smoke` | `qwen3` | `0.85` |
| BF16 snapshot of `lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled` | `qwen3.6-bf16` | `qwen3` | `0.70` |
| `artifacts/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-AWQ-INT4` | `nemotron-omni-awq-ct` | `nemotron_v3` | `0.55` |
| Snapshot of `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` | `nemotron-omni-nvfp4` | `nemotron_v3` | `0.55` |
| Snapshot of `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | `nemotron-omni-bf16` | `nemotron_v3` | `0.70` |

```bash
extra=()
if [[ ${served:?} == qwen3.6-fp8 ]]; then
  extra=(--quantization compressed-tensors --enforce-eager)
fi
bash tools/serve_vllm_docker.sh "${model:?}" \
  --host 127.0.0.1 --port 18080 --served-model-name "$served" \
  --kv-cache-dtype fp8_e4m3 --max-model-len 4096 \
  --gpu-memory-utilization "${fraction:?}" --reasoning-parser "${parser:?}" "${extra[@]}"
```

## Limits

- For a separate Qwen FP8 or Nemotron AWQ smoke check, `--max-model-len 8192` replaces the comparison length. For Nemotron video, append `--media-io-kwargs '{"video":{"fps":2,"num_frames":256}}' --video-pruning-rate 0.5`. The [media probe](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py) embeds the data. Omit `--allowed-local-media-path /` because it grants broad file access. Check the [audio dependency evidence](../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) before testing audio.
- On `Can't load image processor`, check for the matching base `processor_config.json` even for text-only Qwen FP8. Check architecture, key prefixes and dense exclusions against [Quantization](../quantization/README.md) on missing-key errors. Nemotron also needs its custom Python files. Retain the image tag and loader error if a kernel or dtype is unsupported.
- The allocation fraction controls the serving budget. Loaded weights can still leave too little room for cache blocks. Check startup logs before probing. Do not equate this setting with a [process memory limit](memory-guard.md).

## Decisions

See [image compatibility](../../adr/0402-serving-image.md) and [served identity](../../adr/0405-served-identity.md).
