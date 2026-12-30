# Evaluate Muse
[Evaluation](README.md) · [System specification](../README.md)

Use [muse_eval.py](../../../runs/muse-glimmer-1.5-30b/recipes/muse_eval.py) for the [generated-answer pilot](../../adr/0506-fitq-muse.md) on one original BF16 build and one selected FITQ build. For MMLU and ARC-Challenge, use [multiple-choice scoring](#score-multiple-choice) with the local Lightning scoring build. Keep weights, inputs, manifests, launch records and raw replies under ignored `artifacts/` paths.

## Scoring environment

Use a separate Python 3.11–3.13 environment for all three commands. Install `pyarrow==21.0.0 absl-py==2.3.1 langdetect==1.0.9 nltk==3.9.2 immutabledict==4.2.1`. Set `PYTHONPATH` to the parent of [Google Research's instruction_following_eval](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) at commit `e6890f85757dd84e27ca6df2dd30651dafad28e0`. Keep the original file bytes of `evaluation_lib.py`, `instructions.py`, `instructions_registry.py` and `instructions_util.py`. Set `NLTK_DATA` to the directory containing `tokenizers/punkt_tab/english/` extracted from `punkt_tab.zip` (SHA-256 `e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106`). The command checks versions and hashes, seeds language detection and exercises [strict scoring](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/evaluation_lib.py#L79-L113) on passing and failing examples. It downloads nothing.

Stage these files under `$data`. The script's `DATASETS` and `CORPORA` hold the required SHA-256 values.

| Task | Local file | Source |
|---|---|---|
| GSM8K main test | `gsm8k.parquet` | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet) |
| IFEval | `ifeval.jsonl` | [google/IFEval](https://huggingface.co/datasets/google/IFEval/blob/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl) |
| MMLU-Pro test | `mmlu_pro.parquet` | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/blob/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet) |

## Commands

From the repository root in Bash, set `fitq` to the [FITQ source root](https://github.com/Morrowmake/fitq/tree/96a9c26270c7af8ac18615ee94e4cc1f45f9fd1f), `source_model` to the pinned original Muse folder, `data` to the staged directory and `out` to a fresh existing directory in `artifacts/`. Freeze once before generating answers. Set `--context` to the total token limit shared by both launches.

```bash
pilot=runs/muse-glimmer-1.5-30b/recipes/muse_eval.py
python -B "$pilot" freeze --data "$data" --fitq "$fitq" --template "$source_model/chat_template.jinja" \
  --context 65536 --output "$out/manifest.json"
```

The selection key is SHA-256 of compact JSON `[42,"task/id"]`. IDs use the zero-based GSM8K row, IFEval key and MMLU-Pro question ID. Only the `computer science` category enters the MMLU-Pro pool. Each task takes the first 16 distinct eligible questions. The screen excludes a question contained in a text record or message content from either FITQ split after Unicode NFKC normalization, case folding and whitespace collapse. Review the counts in `screening`. This check cannot exclude paraphrases, unrelated training overlap or contamination outside the two files.

Run the following command twice, with one authorized no-draft launch active at a time. Use `build=bf16` first and `build=fitq` second. Set `launch` to that server's launch JSON, `model` to its exact advertised ID, `base` to its root URL such as `http://127.0.0.1:8080` and `hardware` to the measured device and host type.

```bash
python -B "$pilot" run --manifest "$out/manifest.json" --model "$model" --base-url "$base" \
  --launch "$launch" --hardware "$hardware" --output "$out/$build.json"
```

The launch must match the pinned Lightning revision, native Rust renderer, tokenizer, source template, one slot, context and `rht_int8_kv`. Confirm that the launch record belongs to the running process. The service advertises its name and capacity, which cannot authenticate weights. The client sends one user message at a time to `/v1/chat/completions`, with thinking off, greedy decoding, seed 42, top-p 1 and at most 2,048 generated tokens. Any reported draft activity, failed generation, unexpected model or invalid token count blocks comparison.

After collecting both files, score locally with the same script and environment. Use a fresh output file for every command.

```bash
python -B "$pilot" compare --manifest "$out/manifest.json" --baseline "$out/bf16.json" \
  --candidate "$out/fitq.json" --output "$out/comparison.json"
```

## Interpret the report

- Match `manifest_sha256` to the frozen inputs. The command checks ordered task and item IDs, prompt hashes, prompt token counts and the complete protocol. The script hashes, launch details and raw data digests identify the comparison. JSON digests use sorted keys and compact separators.
- Inspect `outcomes` alongside the local replies. Only visible content scores. A length stop, tool call, malformed or hidden-only answer scores zero. GSM8K requires a final `#### 1000` style line with an exact number string after removing valid thousands separators and an optional final period. Decimal places remain significant for the string check, so `5.00` fails against `5`. MMLU-Pro requires a final `Answer: B` style line with one uppercase letter. Repeated answer markers fail. IFEval requires every official instruction to pass on the unmodified visible string.
- Read `scores` for task percentages and the equally weighted mean. `delta_pp` subtracts BF16 from FITQ in percentage points. `retention_pct` divides the FITQ score by BF16 and multiplies by 100. The 95% percentile intervals use 10,000 paired resamples with replacement within each task, seeded with 42. A zero baseline yields a null retention value. Any zero baseline resample yields a null ratio interval for that statistic.
- Disclose hardware, embedding placement, memory limits, token use and median reported decode rate for each build. Retain only the reviewed compact comparison alongside the report. These 48 pairs do not establish full benchmark scores, tool reliability, long-context performance or memory fit on a different device.

## Score multiple choice

[muse_likelihood.py](../../../runs/muse-glimmer-1.5-30b/recipes/muse_likelihood.py) calls `lm_eval.evaluator.simple_evaluate` with the original task definitions, zero examples and no chat template. Use a separate Python 3.11+ environment with `lm-eval==0.4.11`, `tokenizers`, `datasets` and the [scoring runtime](../runtime/fitq-muse.md) dependencies. Stage the `cais/mmlu` subject configurations and `allenai/ai2_arc` configuration `ARC-Challenge` in the local Hugging Face dataset cache first. Scoring forces offline mode.

Start the scoring service with a single slot. The [stock response](../../adr/0506-fitq-muse.md) lacks the required probabilities. Match the listener, advertised model ID and checkpoint to the launch. In PowerShell from the repository root, set `$source_model` to the directory containing the [pinned tokenizer](../../../runs/muse-glimmer-1.5-30b/recipes/muse_source.json), `$url` to the scoring URL such as `http://127.0.0.1:8080/v1`, `$model` to that ID, `$exchange` to the service's private exchange directory using its actual path without a symbolic link and `$out` to a fresh existing output directory. First run a probe.

```powershell
$scriptPath = "runs/muse-glimmer-1.5-30b/recipes/muse_likelihood.py"
$common = @("--tokenizer", $source_model, "--url", $url, "--model", $model, "--exchange", $exchange)
python -B $scriptPath @common --task mmlu_abstract_algebra --limit 2 --output "$out/algebra-probe.json"
```

Check exit status and `scope` after each command. Every positive integer `--limit` applies per subject and marks the result as a probe. The standalone algebra task always yields a probe. For an [authorized full run](../../agents/verify.md#human-gated-full-sweeps), omit the limit and use each of the following commands separately.

```powershell
python -B $scriptPath @common --task mmlu --output "$out/mmlu.json"
python -B $scriptPath @common --task arc_challenge --output "$out/arc_challenge.json"
```

The adapter tokenizes the context without trailing whitespace and the entire context plus choice, both without special tokens. This places trailing whitespace on the choice side. An empty side or changed prefix stops scoring. Within each batch of up to 64 choices, a shared prefix needs one lookup for all requested next tokens. Each original request receives the sum of its conditional natural log probabilities and a flag indicating whether every token was the most likely one. The harness applies its [standard metrics](results.md). ARC-Challenge normalizes by choice length in characters for `acc_norm,none`.

Require `scope` equal to `full` and check `total`, `n-samples`, `n-shot`, versions, seeds and both the scores and standard errors under `results[task]`. Match each `task_hashes` entry to the archived task before comparing scores. The [harness tracker](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.11/lm_eval/loggers/evaluation_tracker.py#L249-L257) hashes the concatenated document, prompt and answer digests in sample order. Only aggregates and metadata leave memory in the output file. Review hardware, tokenizer and serving differences under [ADR 0507](../../adr/0507-muse-likelihood.md). Keep [five-shot GSM8K generation and both filters](results.md) separate.
