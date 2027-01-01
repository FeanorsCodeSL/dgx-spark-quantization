# Convert Holo4-27B for Basalt
[Quantization](README.md) · [System specification](../README.md)

Use this recipe for a mixed FP8 and NVFP4 Holo4-27B pack. It ranks the MLP layers by measured sensitivity, keeps the top ones at 8 bits and calibrates the rest with GPTQ. Basalt is the only loader for the result.

## Setup

Use an approved idle Spark and the [memory guard](../runtime/memory-guard.md). Set `HROOT` to an [ignored local directory](../run-management/artifacts.md) containing the items below, each at the revision in the [run index](../../../runs/holo4-27b/README.md#identify-the-source).

- `venv/` with Python 3.12 and CUDA PyTorch. The K22 host reports torch 2.16.0, transformers 5.27.1, safetensors 0.8.0, numpy 2.6.0, pillow 13.0.0 and accelerate 1.16.0.
- `source/` with the BF16 checkpoint and `drafter/` with DFlash 2.
- `basalt/` with the [Basalt checkout](https://github.com/jesdga95/basalt/tree/50b6aa42a7fb2796c823231a035fb6d5ef9f2b9b). The packer imports its conversion modules.
- `calib.jsonl` and `probe.jsonl` with your [records](#records).

```bash
export HROOT="${HROOT:?Set HROOT to the absolute local build root}"
recipes="$PWD/runs/holo4-27b/recipes"
guard=(bash tools/run_under_memcap.sh "$HROOT/venv/bin/python" -B)
```

## Records

Each JSONL line has `id`, `domain` and `messages` in chat format, including the assistant replies to measure. Add `tools` when the conversation uses them. An image is a content part `{"type": "image", "image": "<local path>"}`. The scripts read `domain` to group scores. Use `screenshots`, `window_controls` or `general_text`. Any other value counts only toward the total.

The K22 build used 192 calibration records with 427,063 tokens: 64 synthetic screenshots, 32 synthetic lists of window controls, 80 samples from the [FITQ calibration set](https://github.com/Morrowmake/fitq) and 16 Spanish prompts. The ranking used 16 of those records (eight, four, four and none). A script drew the screenshots. Keep test records separate from both sets.

Text-only records are cut at `--max-text-tokens`. If the cut falls before the first assistant reply, the scripts score the last three quarters of the prompt instead. Set a limit that keeps the replies. Records with images are never cut.

## Flow

1. Check the source. The command validates every shard header and requires finite logits on up to four records. It records the logit hashes without comparing them with another implementation.

   ```bash
   "${guard[@]}" "$recipes/holo4_parity.py" --model "$HROOT/source" --probe "$HROOT/probe.jsonl" --out "$HROOT/parity.json"
   ```

2. Measure each MLP layer alone at NVFP4 and at FP8 against the BF16 predictions. `--layer-end` is inclusive. To share the work, give each Spark its own range and output file. The recorded ranges were 0–21, 22–42 and 43–63.

   ```bash
   "${guard[@]}" "$recipes/holo4_sensitivity.py" --model "$HROOT/source" --probe "$HROOT/probe.jsonl" --layer-start 0 --layer-end 63 --out "$HROOT/sensitivity.json"
   ```

3. Rank the layers by how much FP8 reduces the drift on screenshots plus general text, then take the top 22. This command repeats the choice from the [saved measurements](../../../runs/holo4-27b/results/sensitivity.json). Change 22 to 28 for K28.

   ```bash
   python -B -c "import json; rows=json.load(open('runs/holo4-27b/results/sensitivity.json'))['layers']; gain=lambda r: sum(r['nvfp4'][k]-r['fp8'][k] for k in ('vision','text')); print(*sorted(r['layer'] for r in sorted(rows,key=gain,reverse=True)[:22]),sep=',')"
   ```

4. Convert into a fresh directory. Pass both `amax` options because the script defaults to `mse`. The K22 conversion took 7,599 seconds.

   ```bash
   layers=30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,53
   "${guard[@]}" "$recipes/holo4_quantize.py" --model "$HROOT/source" --calib "$HROOT/calib.jsonl" --out "$HROOT/k22" \
     --fp8-mlp-layers "$layers" --attn-fp8-mode amax --mlp-fp8-mode amax --mlp-nvfp4-mode gptq \
     --damp 0.01 --max-text-tokens 3072 --max-image-side 1280
   ```

   The script works through the layers in order. Each one is calibrated on the output of the layers already converted. Attention and linear-attention projections become FP8 with one scale per tensor (`amax / 448`). It writes one shard per layer, then the embedding, final norm, output head and vision tower in BF16. Require `QUANT_DONE` and inspect `quant_manifest.json`.
5. [Measure the drift](../evaluation/drift.md) of the converted directory.
6. Pack the weights and the drafter into one file. Require `PACK_VERIFIED`, no `mtp` section, 66 FP8 and 126 NVFP4 MLP tensors for K22, and both `has_dflash` and `has_vision`.

   ```bash
   "${guard[@]}" "$recipes/holo4_pack_basalt.py" --basalt-repo "$HROOT/basalt" --checkpoint "$HROOT/k22" --drafter "$HROOT/drafter" \
     --out "$HROOT/Holo4-27B-K22-FP8-GPTQ-NVFP4.basalt" --name Holo4-27B-K22-FP8-GPTQ-NVFP4 --workers 8
   ```

   The packer extends Basalt's own plan in two ways. It accepts FP8 as well as NVFP4 in the MLP layers, and it omits the multi-token prediction layer that the configuration announces but the checkpoint lacks. Basalt rounds the output head to FP8 with one scale per row. The packer then checks every section hash.

## Limits

`holo4_quantize.py` accepts an existing output directory and overwrites shards of the same name. Always choose a fresh one. An interrupted conversion cannot resume. The window-control scores in the recorded ranking are unusable because the 1,024-token limit in `holo4_sensitivity.py` cut those records before the replies. They also affect its `all` figures. Packing proves file integrity only. Check the served model separately.

## Decision

- [Keep the most sensitive Holo4 layers at 8 bits](../../adr/0313-holo4-mixed-precision.md)
