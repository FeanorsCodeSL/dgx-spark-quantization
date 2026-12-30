# Convert Qwen text to dynamic FP8
[Quantization](README.md) · [System specification](../README.md)

Choose this Qwen W8A8 recipe for text when the loader supports dynamic FP8. It needs no calibration prompts.

## Flow

1. Follow [output preparation](output.md#preparation) and run the [FP8 self-test](../../agents/verify.md#fast-per-ticket--per-bug-live-checks). Use the default Hub ID shown below. The writer retrieves the outer `config.json` through `hf_hub_download`, so a local directory alone is insufficient. `HF_CACHE` defaults to `~/.cache/huggingface` and overrides both `HF_HOME` and `TRANSFORMERS_CACHE`.

```bash
bash tools/run_under_memcap.sh env MODEL_ID="lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled" HF_CACHE="$PWD/hf-cache" SAVE_DIR="$PWD/artifacts/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-FP8-Dynamic" .venv/bin/python runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py
```

2. The driver requires `SAVE_DIR`. It loads the BF16 model and tokenizer with remote code disabled. It removes `visual`, `vision_tower` and `mtp` where present and requires `model.model.layers`. It converts eligible outer and decoder linear weights, including full attention and shared projections, plus routed experts from layer zero onward. It preserves biases, `mlp.gate`, `shared_expert_gate`, DeltaNet (`linear_attn`), embeddings, norms and `lm_head`.
3. For each output row of each matrix it computes `max(max(abs(w)) / 448, 1e-12)` in FP32, divides by that scale, clamps to ±448 and casts to `torch.float8_e4m3fn`. It processes fused experts slice by slice. After stripping and after each layer, RSS above 105 GiB raises an error. Each layer ends with garbage collection and CUDA cache release when available.
4. [Check the output](output.md). Every key starts with `language_model.`. Linear `.weight_scale` has shape `[out,1]`. Under `model.layers.<i>.mlp.experts`, `gate_up_proj` and `down_proj` retain shapes `[E,2I,H]` and `[E,H,I]` for expert count E, intermediate width I and hidden width H. Each appends `_weight_scale` for its `[E,out,1]` scales.
5. Check `Qwen3_5MoeForConditionalGeneration` and the validated `compressed-tensors` / `float-quantized` configuration. It targets `Linear`, lists skipped linear names with prefixes, uses symmetric static channel weights with minmax and symmetric dynamic token inputs. It stores no activation scale. The tokenizer saves alongside the shards. Saving generation settings can warn without failing.

## Limits

The outer configuration retains vision metadata. Use the [Qwen FP8 comparison arguments and image processor check](../runtime/model-arguments.md) when serving the text weights. The synthetic check verifies keys, shapes, types and mean relative error below 0.05 on toy tensors. It never writes a checkpoint or tests a loader.

## Decision

- [Match Qwen expert storage to each loader](../../adr/0301-qwen-experts.md)
- [Use dynamic FP8 for Qwen text](../../adr/0302-fp8-precision.md)
- [Convert Qwen FP8 in place](../../adr/0303-fp8-memory.md)
