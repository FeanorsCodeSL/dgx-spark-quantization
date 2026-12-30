# Inspect a source model
[Quantization](README.md) · [System specification](../README.md)

Before selecting weights, compare the classes and names the source actually exposes. Both inspectors enable `trust_remote_code=True`. Review the snapshot and custom code first.

## Flow

1. Use Bash at the repository root with the [recipe environment](../engineering/README.md) and [memory guard](../runtime/README.md). Set `SNAPSHOT` to the reviewed local BF16 directory. For Nemotron check imports for `timm`, `open_clip` and `librosa` as well. Choose one command.

```bash
bash tools/run_under_memcap.sh env BF16_MODEL="${SNAPSHOT:?}" .venv/bin/python runs/qwen3.6-35b-distill/recipes/inspect_modules.py
```

```bash
bash tools/run_under_memcap.sh env HF_HOME="$PWD/hf-cache" MODEL_ID="${SNAPSHOT:?}" .venv/bin/python runs/nemotron-3-nano-omni-30b-a3b/recipes/inspect_modules.py
```

2. Both scripts also accept a model ID, which can trigger a download. Qwen requires `BF16_MODEL`. Nemotron defaults to `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`. Both use automatic dtype and print the exact `Linear` class count and the first 3,000 and last 100 keyword matches. Check the exit code before relying on output.
3. For Qwen distinguish `mlp.gate` from `shared_expert.gate_proj`. Check for `mlp.experts` as a fused container alongside `self_attn` and `linear_attn` projections. A linear count misses the container's bare parameters.
4. For Nemotron compare the [saved inspection](../../../runs/nemotron-3-nano-omni-30b-a3b/results/module_inspection.txt) with the class histogram, truncated representation, sample parameter shapes and media names. Its 6,355 linear modules span the whole wrapper. The 52 blocks include 23 Mamba2, 23 MoE and six attention mixers. The 5,934 expert-related tensors include 46 shared weights. The first routed pair under `language_model.backbone.layers.1.mixer.experts.0` has `up_proj.weight [1856,2688]` and `down_proj.weight [2688,1856]`. No three-dimensional expert candidates appear.

## Limits

The Nemotron layer probe reports `layer_container_path = None` because its candidate list omits `language_model.backbone.layers`. The parameter dump shows that path. The filter also misses the `mlp1` vision bridge. Check the source index and [preflight](awq-compressed-tensors.md) separately. Neither inspector performs inference.

## Decision

- [Inspect the loaded model on CPU](../../adr/0300-inspection.md)
