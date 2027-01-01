# Measure drift from BF16
[Evaluation](README.md) · [System specification](../README.md)

Use this check to see how far a converted Holo4-27B checkpoint moves from the original model's predictions. It runs in PyTorch on the directory written by the [conversion](../quantization/holo4-basalt.md), before packing. The [Holo4 report](../../../runs/holo4-27b/REPORT.md#drift-from-bf16) owns the results.

## Flow

Use the shell from the [Holo4 setup](../quantization/holo4-basalt.md#setup) and test records in the [same format](../quantization/holo4-basalt.md#records), separate from calibration.

1. Save the reference predictions once.

   ```bash
   "${guard[@]}" "$recipes/holo4_eval_kld.py" ref --model "$HROOT/source" --eval "$HROOT/test.jsonl" --out "$HROOT/reference" --max-text-tokens 3072
   ```

2. Score each build against that reference. The command expands the FP8 and NVFP4 weights to BF16 and applies the same output head rounding as Basalt.

   ```bash
   "${guard[@]}" "$recipes/holo4_eval_kld.py" score --base-model "$HROOT/source" --quant-dir "$HROOT/k22" --eval "$HROOT/test.jsonl" --ref "$HROOT/reference" --out "$HROOT/k22-drift.json"
   ```

3. Read `assistant_only` and `by_domain_assistant_only`. They exclude records cut before the first reply. `all` includes them. Check `dequant_counts` against the number of converted tensors.

| Field | Meaning |
|---|---|
| `mean_kld` | Mean Kullback–Leibler divergence per answer token, in nats. It uses the 256 most likely reference tokens and one remainder. Lower is closer. |
| `top1_pct` | Share of positions where both models prefer the same token |
| `ppl_ratio` | Perplexity of the build divided by that of BF16. A value below 1 does not show a better model. |
| `*_ci95` | Interval from 2,000 resamples of whole conversations |

## Task samples

[holo4_eval_pilot.py](../../../runs/holo4-27b/recipes/holo4_eval_pilot.py) asks 16 GSM8K and 16 MMLU-Pro computer science questions. It picks them by a fixed hash from local `gsm8k.parquet` and `mmlu_pro.parquet` files. Use `--backend openai` for a served pack and `--backend transformers` for BF16. Add `--thinking` for the second mode. A request error counts as a wrong answer, so check each row for `error`.

```bash
python -B runs/holo4-27b/recipes/holo4_eval_pilot.py --backend openai --bench-dir "$HROOT/bench" --base-url http://127.0.0.1:8811/v1 --model-id holo4-k22 --out "$HROOT/k22-text.json"
```

## Limits

Drift compares predictions on fixed text. It does not measure task success or exercise the serving engine. Compare intervals only between builds scored on the same records and reference.
