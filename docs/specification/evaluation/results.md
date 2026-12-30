# Validate and compare results
[Evaluation](README.md) · [System specification](../README.md)

Use this procedure to audit a [benchmark](benchmark.md) before quoting a difference. The [Qwen](../../../runs/qwen3.6-35b-distill/REPORT.md) and [Nemotron](../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) reports own the measurements. The latter includes [NVIDIA's NVFP4 comparison](../../adr/0505-nvfp4.md).

1. Find the build under `runs/<slug>/results/<build>_full/`. Match the start and end model in `run.log`, inspect warnings and require `rc=0` for `gsm8k`, `mmlu` and `arc-c`. For a fresh run, verify the files belong to this invocation. A null-content warning warrants sample review even with a zero status. Published Qwen logs and results show the original working folder as `/workspace`.
2. Find one new `<task>/<served-name>/results_*.json` per task. Check `model_name` and `config.model_args.model` against the log and directory. Review the tokenizer, endpoint, `lm_eval_version`, `n-shot`, seeds, chat template hash and `config.limit` against the baseline. Verify the counts below for the stored full sets. Sum `n-samples` over leaf tasks and require `effective` to match `original`.

| Task | Items and examples per prompt | Read under `results[task]` |
|---|---|---|
| `gsm8k` | 1,319 items, five examples | `exact_match,strict-match` uses a number after `#### `. `exact_match,flexible-extract` looks for a numeric answer without requiring that marker. Keep both. |
| `mmlu` | 14,042 items over 57 subjects, zero examples | `acc,none` is the sample-weighted accuracy. Use the subject rows for detail. |
| `arc_challenge` | 1,172 items, zero examples | Keep raw `acc,none` and length-normalized `acc_norm,none` separate. Their rankings can differ. |

3. Compare each build with [its own BF16 baseline](../../adr/0502-baseline.md). Report each score with the corresponding `_stderr` field before the comma. Subtract the unrounded BF16 score from the build score, multiply by 100 and round once for signed percentage points. Treat gaps within one baseline standard error as ties for selection. A single score's standard error cannot establish the significance of a paired difference. Equal aggregate scores do not establish identical answers.
4. Retain the [reviewed evidence](../../adr/0503-retention.md). For missing answers, inspect local `samples_*.jsonl` alongside the parser settings and token budget. Aggregate results cannot reconstruct individual replies. These three text tasks establish neither media quality nor throughput.
