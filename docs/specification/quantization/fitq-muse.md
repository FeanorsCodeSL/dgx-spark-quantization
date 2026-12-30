# Check and compress Muse text weights
[Quantization](README.md) · [System specification](../README.md)

Use this procedure for the text-only Muse Glimmer 1.5 30B FITQ trial. The [source pins](../../../runs/muse-glimmer-1.5-30b/recipes/muse_source.json) list the required local files for [Muse](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) and its [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c). Each pair gives bytes and the Git blob SHA-1 or LFS SHA-256.

## Setup

Use an approved idle Spark with one visible GPU, local NVMe and the [default memory scope](../runtime/memory-guard.md#check-the-scope). Use a dedicated Python 3.12 environment with CUDA 13.0 and the package versions in [`muse_parity.VERSIONS`](../../../runs/muse-glimmer-1.5-30b/recipes/muse_parity.py). Keep the clean [FITQ 2.0.4 checkout](https://github.com/Morrowmake/fitq/tree/96a9c26270c7af8ac18615ee94e4cc1f45f9fd1f), including `reader2`, beside the input snapshots and environment under an [ignored local directory](../run-management/artifacts.md). The recipe checks a combined SHA-256 of both runtime trees, excluding Python bytecode. It disables Hub downloads and model-provided code.

From the repository root in Bash, set `FROOT` to that directory. The commands assume `venv/`, `fitq/`, `muse/` and optionally `assistant/` inside it. Use a separate environment for benchmarks.

```bash
set -eu
export FROOT="${FROOT:?Set FROOT to the absolute local trial root}"
export PYTHONPATH="$FROOT/fitq" CUDA_HOME=/usr/local/cuda
export PATH="$FROOT/venv/bin:$CUDA_HOME/bin:$PATH"
export HF_HOME="$FROOT/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=12.1
export MAX_JOBS=4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export XDG_CACHE_HOME="$FROOT/cache" TRITON_CACHE_DIR="$FROOT/cache/triton"
export CUDA_CACHE_PATH="$FROOT/cuda" TORCH_EXTENSIONS_DIR="$FROOT/torch"
export FITQ_CACHE_DIR="$FROOT/cache/fitq"
recipes="$PWD/runs/muse-glimmer-1.5-30b/recipes"
guard=(bash tools/run_under_memcap.sh python -B)
```

## Parity

```bash
"${guard[@]}" "$recipes/muse_parity.py" --source "$FROOT/muse" --out "$FROOT/parity.json"
```

[The parity command](../../../runs/muse-glimmer-1.5-30b/recipes/muse_parity.py) checks file contents, shard names, 1,436 indexed tensors and BF16 ranges. It takes the first 2,049 token IDs from FITQ's bundled evaluation records, encoding each without special tokens. It uses raw text or joins string message contents with LF. At lengths 32, 2,048 and 2,049 it compares the final-position logits of Transformers `MuseGlimmerForConditionalGeneration` with FITQ `DecoderArch`. Both run BF16 scaled dot-product attention without a cache. The reference leaves memory before the adapter streams 52 layers, applies the final norm and scores the last token through its scaled, soft-capped head.

Require exit zero, finite vectors covering the vocabulary, identical top tokens and hashes and zero maximum absolute error. Hash token IDs as little-endian 64-bit integers and logits as contiguous FP32. Resolve any mismatch before conversion. These inputs establish agreement only for the tested forward passes. A rejected source leaves the output path available for a retry. A completed comparison with differing finite logits retains its report and fails.

## Build

[The builder](../../../runs/muse-glimmer-1.5-30b/recipes/muse_build.py) runs every stage through `--through`. Start with a new trial directory and inspect the plan and dry run. Continue only after checking the estimates. To try the smaller budget, change `size` to `9.25G` and start a fresh trial. G denotes decimal gigabytes.

```bash
size=10G
trial="$FROOT/trial-$size"
build=("${guard[@]}" "$recipes/muse_build.py" --source "$FROOT/muse" --parity "$FROOT/parity.json" --size "$size" --out "$trial")
"${build[@]}" --through dry-run
```

The plan previews a width allocation. The dry run must include the bundled seven-domain calibration corpus, full Fisher sensitivity and verification. The converter requires at least 675.5 GB free or the estimated scratch space plus 100 GB, whichever is larger. It omits vision. Use the same shell and paths to continue through each stage.

To hand off a completed stage to another idle Spark, use the same absolute paths on a fresh local volume. Match the GPU model, runtime and checkout. Copy the pinned source files, exact parity JSON, completed trial records, resources, logs and outputs. Transfer only after a successful phase exit. Check the completion digest at both ends. Run `--resume --through convert` on the receiving node after a raw handoff to validate all fingerprints. Keep only one active writer. Do not copy in-progress scratch or edit recorded paths.

```bash
"${build[@]}" --resume --through convert
"${build[@]}" --resume --through heal
"${build[@]}" --resume --through select
"${build[@]}" --resume --through draft --assistant "$FROOT/assistant"
```

The last command is optional. It uses `fitq drafter --linear fq4 --pin-target-weights` and requires `fitq.convert.drafter.pairs` to confirm the exact selection.

## Evidence

- `protocol.json` binds source, runtime, parity, budget, GPU and corpora. Inspect `plan.json`, `dry-run.json` and each `*.resources.json` for settings, elapsed seconds, scope peak bytes and sampled free disk. Disk samples can miss brief peaks. The memory peak covers the whole invocation.
- `raw.verify.json`, `healed.verify.json` and `draft.verify.json` require every payload, positive scale and sample decode counts, valid manifest and weight digests and no errors. Target folders also need verified source files, configuration and tokenizer. The standalone assistant has no tokenizer checks. See `pair.json` for the target identity.
- `heal.json` gives the internal tuning result. Keep `raw/` intact. Check `raw.eval.json`, `healed.eval.json`, `comparison.json` and `selection.json` separately. The recipe checks bundled records for shared known roots and identical text or messages. Missing root IDs limit this check. It compares all valid next-token positions with matched IDs, lengths and masks. Review actual lengths, long-pass omissions and high-confidence flips. Prefer changed weights with lower mean forward KL and no increase in perplexity. Ties and unchanged weights retain raw. Invalid comparisons retain raw and exit nonzero. These diagnostics do not measure serving context, benchmark retention or consumer GPU fit.
- `--resume` checks completed stages against chained file hashes. An occupied partial stage stops the run. Preserve its logs and isolate the failed trial before retrying with a fresh destination. A `*.started.json` marker alone does not establish completion.

## Decision

- [Require Muse logit parity and independent weight selection](../../adr/0312-fitq-muse.md)
