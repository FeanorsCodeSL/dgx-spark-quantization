# Calibrate Nemotron Omni for compressed-tensors
[Quantization](README.md) · [System specification](../README.md)

Use this recipe for Nemotron Omni with a compressed-tensors W4A16 loader. The ungated squared-ReLU experts have individual up and down projections.

## Flow

1. Follow [output preparation](output.md#preparation) and [inspection](inspection.md). Run the [self-test](../../agents/verify.md#fast-per-ticket--per-bug-live-checks) with the GPT-2 tokenizer cached. Use the reviewed BF16 snapshot. For the recorded revision under a direct `hf download --cache-dir "$PWD/hf-cache"` cache, run the preflight below.

```bash
src="$PWD/hf-cache/models--nvidia--Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/snapshots/d15962741057ae3a07147df504060e9f0838224e"
recipe="runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py"
bash tools/run_under_memcap.sh env SRC_DIR="$src" HF_HOME="$PWD/hf-cache" .venv/bin/python "$recipe" --dry-run
```

2. Require `--dry-run OK` and exit zero. The full BF16 wrapper loads on CPU with eager attention and trusted model code. The recipe checks the inner language model for exactly 5,888 eligible linear modules (23 layers × 128 experts × two projections), six matched attention norms and 23 matched MoE norms. Inspect examples as well. A mismatch stops the job before calibration.
3. Run conversion in the same shell. The driver repeats preflight after freeing `vision_model`, `sound_encoder` and `sound_projection`.

```bash
bash tools/run_under_memcap.sh env SRC_DIR="$src" DST_DIR="$PWD/artifacts/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-AWQ-INT4" HF_HOME="$PWD/hf-cache" .venv/bin/python "$recipe"
```

4. `build_recipe` excludes layer zero, Mamba input and output, attention Q/K/V/O, shared experts, routing, embeddings, final norm and output head. It maps block norms to attention Q/K/V and routed up projections. Only the latter participate in quantization. `AWQModifier` uses duo scaling and 20 grid points. `oneshot` calibrates `wrapper.language_model` on 256 `open_platypus` prompts up to 2,048 tokens with `output_dir=None` and `save_compressed=False`.
5. `ModelCompressor` compresses in memory. The writer keeps state references, releases modules, restores `language_model.` and merges dense `vision_model.`, `mlp1.`, `sound_encoder.` and `sound_projection.` tensors from source. It copies top-level Python files and available `AUX_FILES`, including the tokenizer and preprocessor configuration.
6. [Verify the output](output.md). Under `language_model.backbone.layers.<i>.mixer.experts.<j>` expect `up_proj` and `down_proj` each with `weight_packed`, `weight_scale` and `weight_shape`. Reject fused or gate projections here. Check dense `mixer.in_proj.weight` and `out_proj.weight` on Mamba layers. The wrapper remains `NemotronH_Nano_Omni_Reasoning_V3`. Check `compressed-tensors` / `pack-quantized`, `compressed` status and `config_groups.group_0.weights` for symmetric four-bit minmax groups of 64 without stored zero points. Dense mixer ignores cover `language_model.backbone`, `language_model.model`, `backbone` and `model`.

## Limits

The [classifier](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/_classify.py) filters by rank, suffix, substring and layer. The recipe builds independent ignore expressions. Counts alone cannot prove member identity or balance-layer matches. The synthetic test uses a two-layer Llama and checks in-memory keys only. Neither check exercises serialization or multimodal inference.

## Decision

- [Concentrate INT4 on routed experts](../../adr/0305-int4-selection.md)
- [Use symmetric packed groups of 64 for Nemotron](../../adr/0306-nemotron-format.md)
- [Calibrate the inner Nemotron language model](../../adr/0307-nemotron-calibration.md)
- [Cover source and runtime names in dense exceptions](../../adr/0308-nemotron-names.md)
- [Stream checkpoint tensors into shards](../../adr/0309-bounded-output.md)
