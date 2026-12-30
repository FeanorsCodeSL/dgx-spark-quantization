# Pack Qwen in AutoAWQ GEMM format
[Quantization](README.md) · [System specification](../README.md)

Choose this Qwen W4A16 recipe for AutoAWQ GEMM storage with dense vision weights. It applies round-to-nearest (RTN) without calibration.

## Flow

1. Follow [output preparation](output.md#preparation). Set `SNAPSHOT` to the local BF16 snapshot of `lordx64/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled`. Run the [imported roundtrip](../../agents/verify.md#fast-per-ticket--per-bug-live-checks) for a check alone. Running the script with any argument, even `--selftest`, proceeds from that check into conversion.

```bash
bash tools/run_under_memcap.sh env SRC_DIR="${SNAPSHOT:?}" DST_DIR="$PWD/artifacts/Qwen3.6-35B-A3B-Claude-4.7-Opus-Reasoning-Distilled-AWQ-INT4" .venv/bin/python runs/qwen3.6-35b-distill/recipes/awq_gemm.py
```

2. The writer groups the source index by shard and reads all keys in each listed file once. It considers rank-two or rank-three tensors ending in `.weight`, `.gate_up_proj` or `.down_proj`. It copies layer zero, `visual`, `linear_attn`, `self_attn`, `shared_expert`, `mtp`, `lm_head`, norms, `embed_tokens` and the exact router suffix `mlp.gate.weight` unchanged.
3. It splits each eligible three-dimensional tensor by expert (256 required). For `gate_up_proj` the first half of output rows becomes `gate_proj` and the second becomes `up_proj`. It keeps `down_proj` whole per expert. Unexpected projections fail assertions.
4. For a matrix `[out,in]` transpose and group 128 inputs per output. Compute `s = (max - min) / 15` in FP32. Clamp `round(-min / s)` to 0–15 for the zero point. Round `s` through FP16 before computing `round(w / rounded_s) + zero_point`, then clamp to 0–15. Substitute one for a zero divisor only.
5. Pack eight consecutive outputs into each INT32. Input lane `i` moves to bit offset `4 * order[i]` for `order = [0,4,1,5,2,6,3,7]`. Input width must divide into full groups and output width into full packs. Under `experts.<j>.<projection>` check INT32 `qweight [in,out/8]`, INT32 `qzeros [in/128,out/8]` and FP16 `scales [in/128,out]`.
6. [Verify the checkpoint](output.md). The source configuration gains `Qwen3_5MoeForConditionalGeneration` and `quant_method=awq`, `version=gemm`, `bits=4`, `group_size=128` and `zero_point=true`. The [recipe's QUANTIZATION_CONFIG](../../../runs/qwen3.6-35b-distill/recipes/awq_gemm.py) defines the loader exclusions separately. The writer copies available tokenizer, chat template, processor and generation files.

## Limits

The seeded 16 × 128 roundtrip requires maximum absolute error below 0.05. Its inverse uses the same permutation, so verify loader compatibility separately. Copying dense weights preserves their source dtype.

## Decision

- [Match Qwen expert storage to each loader](../../adr/0301-qwen-experts.md)
- [Pack Qwen weights with data-free rounding](../../adr/0304-gemm-format.md)
- [Concentrate INT4 on routed experts](../../adr/0305-int4-selection.md)
