# Serve and probe Muse Glimmer 1.5 30B
[Runtime](README.md) · [System specification](../README.md)

Use this procedure on an authorized host with one idle NVIDIA GPU. The guarded Linux launch covers the BF16 reference, the text-only FITQ build and its optional paired assistant. For next-token likelihoods use the [separate scoring build](#score-raw-prefixes). See [the launch decision](../../adr/0406-fitq-muse.md) and [test contract](stories/fitq-muse.md).

## Prepare the runtime

Use local, reviewed checkouts of [HDLab Lightning](https://github.com/pora1245/hdlab-Lightning/tree/462ced3b446cc386b26f880643f13de838701a8a) and [FITQ](https://github.com/Morrowmake/fitq/tree/96a9c26270c7af8ac18615ee94e4cc1f45f9fd1f). Keep both Git checkouts intact. Use Python 3.11+ from the conversion environment with FITQ on `PYTHONPATH` and `tokenizers` for the probe. Check [scope limits](memory-guard.md#check-the-scope), available disk, the selected GPU and the free loopback port before launch.

Set `FROOT` to an absolute, run-owned directory under `artifacts/` containing `lightning/` and `fitq/`. Use fresh build directories. Build GB10 kernels for SM 12.1 with the CUDA toolkit, CMake and Lightning's pinned Rust toolchain. Select the actual GPU architecture on other hosts. Use the same backend for both binaries.

```bash
export PYTHONPATH="$FROOT/fitq"
L="$FROOT/lightning"
cmake -S "$L" -B "$FROOT/build" -DHDLAB_WITH_CUDA=ON -DHDLAB_FAST_FMAD=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121-real -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$FROOT/build" --parallel 4
(cd "$L" && HDLAB_BACKEND_LIB_DIR="$FROOT/build/cuda" CARGO_TARGET_DIR="$FROOT/target" \
  cargo build --locked --release --jobs 4 --bin hdlab-serve --bin hdlab-worker)
```

Omitting `HDLAB_BACKEND_LIB_DIR` selects a CPU mock. The [launcher](../../../runs/muse-glimmer-1.5-30b/recipes/muse_serve.py) uses `ldd` to check the resolved backend and `readelf` to check for CUDA kernels. A live response still requires compatible kernels, loader and weights.

## Launch one build

From the repository root set `SRC` to the verified original checkpoint. Set `OUT` to a new run-owned directory. Use the same values in the probe shell. The service runs in the foreground with a single GPU, slot and replica. Preserve its startup log, especially the sealed arena and effective cache length.

```bash
recipes=runs/muse-glimmer-1.5-30b/recipes
OUT=$(mktemp -d "$FROOT/session.XXXXXXXX") || exit 1
model=muse-bf16
checkpoint="$SRC"
mode=(--format bf16)
bash tools/run_under_memcap.sh env CUDA_VISIBLE_DEVICES=0 python -B "$recipes/muse_serve.py" \
  --lightning "$L" --bin-dir "$FROOT/target/release" --backend-dir "$FROOT/build/cuda" \
  --checkpoint "$checkpoint" --model "$model" "${mode[@]}" --context 65536 \
  --base-url http://127.0.0.1:8080 --output "$OUT/launch.json" >"$OUT/server.log" 2>&1
```

For each trial set the three variables below and repeat the launch command with a fresh `OUT`. Use the selected verified FITQ directory as `TARGET` and its converted assistant directory as `DRAFT`.

| Trial | `checkpoint` | `model` | Bash array |
|---|---|---|---|
| FITQ without drafting | `"$TARGET"` | `muse-fitq` | `mode=(--format fitq --host-embed --max-vram 11g)` |
| FITQ with drafting | `"$TARGET"` | `muse-fitq-draft` | `mode=(--format fitq --host-embed --max-vram 11g --drafter "$DRAFT")` |

BF16 checks the source manifest and index, uses GPU embeddings and defaults to `--max-vram max`. FITQ runs a fresh payload and sample decode verification, checks the digest and uses `fitq.convert.drafter.pairs` to require a supplied assistant pinned to the exact target weights. A generic architecture match fails. FITQ defaults to host embeddings. Use `--no-host-embed` to measure GPU placement. Layers stay on the GPU. Use `--max-vram max` to investigate an uncapped launch separately. The `11g` budget means 11 GiB and is a simulation on a larger card. A failure at that budget remains a miss. Keep the error and replan a smaller candidate.

Both modes use `rht_int8_kv`, no vision, no prefix cache and the same request and total KV limits. Set `--context` from 12,288 to 65,536 tokens. The profile reserves a 4,096-token minimum for each of three resident slots, including two internal slots. Lightning detects Muse in the tokenizer configuration or its fallback `chat_template.jinja` and [renders prompts in Rust](https://github.com/pora1245/hdlab-Lightning/blob/462ced3b446cc386b26f880643f13de838701a8a/crates/hdlab-serve/src/request.rs#L1065-L1231). The launcher checks both template and renderer hashes and clears inherited `HDLAB_*` overrides.

## Probe and stop

Wait for the exact ID at `GET /v1/models` within the [readiness deadline](../../agents/verify.md#prerequisites-and-environment-setupteardown). The launch file records an attempt. Run the [probe](../../../runs/muse-glimmer-1.5-30b/recipes/muse_probe.py) on the same host as the same user. It checks the checkpoint, live process arguments, listener ownership, advertised ID, slot count, tools and text-only mode.

```bash
bash tools/run_under_memcap.sh python -B "$recipes/muse_probe.py" \
  --launch "$OUT/launch.json" --checkpoint "$checkpoint" --model "$model" \
  --base-url http://127.0.0.1:8080 --output "$OUT/probe.json" --transcript "$OUT/replies.jsonl"
```

Stop the owned foreground process with Ctrl+C on completion, failure or cancellation. Check that the recorded PID, GPU worker and loopback listener are gone before starting another build. Leave unrelated processes untouched.

## Read the evidence

- Require `ok` and inspect every row. The probe checks four exact visible replies, ordinary and streamed `lookup_code` calls, each replay by call ID, and a no-call control with tools available. Reasoning alone cannot pass.
- For totals of 2,048, 4,096, 16,384, 32,768 and 65,536 tokens, the probe places a marker near the start and fills the rendered prompt with the local tokenizer. The server must report exactly the target minus 256 input tokens and finish normally with the marker visible. The 256 tokens are reserved output capacity. Actual generated tokens and totals are separate. A missing count, wrong answer, length stop or unavailable step fails the run.
- Compare matching rows for elapsed seconds, first-token latency, prefill and decode throughput, proposed and accepted tokens and acceptance fraction. A draft launch with zero observed proposals fails. Nulls mean unavailable or undefined. Scope peak bytes include CPU and other memory charged to the cgroup. The GPU sample is taken after the probes. Collect independent peak GPU and paging measurements for any hardware claim.
- Keep launch, probe and startup logs under `artifacts/`. The optional local transcript holds ordinary and reassembled streamed replies including any reasoning. Exclude it from Git. Retain only [reviewed evidence](../../adr/0503-retention.md) with the run. BF16 weight identity hashes the sorted compact JSON map of shard names to SHA-256 values. FITQ uses the verified logical weight digest.

## Score raw prefixes

Use the [scoring adapter](../../../runs/muse-glimmer-1.5-30b/recipes/muse_score_runtime.py) for likelihoods of specific token IDs. Keep the ordinary server for generation and speed tests. See [ADR 0407](../../adr/0407-muse-scoring.md).

1. Start with the [pinned Lightning checkout](#prepare-the-runtime) at `L`. Choose a new path `STAGE` under an existing run-owned parent outside that checkout. Run `python -B runs/muse-glimmer-1.5-30b/recipes/muse_score_runtime.py --lightning "$L" --stage "$STAGE"`. It checks the clean revision, exports tracked files locally and requires one match per edit before extracting. An occupied destination fails.
2. Build the staged source with a separate CUDA backend and Cargo target directory for the actual host architecture. Keep the same checkpoint, paired draft, profile, cache precision, execution and memory settings as the comparison service. Check the loaded backend path. Run only one server at a time.
3. Set `MUSE_SCORE_DIR` in the server environment to a fresh absolute, private local directory outside the source and weights. Launch the staged `hdlab-serve` directly with the verified FITQ profile and `--listen 127.0.0.1:8080 --api-key local --slots 1 --replicas 1 --prefix-cache off --no-vision`. The [Linux launcher](#launch-one-build) validates the ordinary renderer and cannot launch this modified build. Verify the listener PID, process arguments, checkpoint and worker before querying. Use a single local client.
4. Import `MuseScorer` from `muse_score_runtime` with the recipes directory on `PYTHONPATH`. Pass `url="http://127.0.0.1:8080/v1"`, `model` equal to the exact served ID and `exchange` equal to the same directory as an absolute `Path`. Construction checks the sole model and slot at `GET /v1/models`. The client accepts numeric loopback addresses `127.0.0.1` and `[::1]`, ignores proxies and follows no redirects.
5. Call `score(prefix, targets)` with two nonempty sequences of integer IDs in `0..202047`. Reserve space for one output token. The result is a dictionary of requested natural log probabilities and the greedy token ID. NumPy accelerates normalization when installed. Both paths use double precision, subtract the maximum before exponentiation and include the full vocabulary. Close the client with `close()` in a `finally` block.

The request uses `POST /v1/completions`, a raw `muse_prefix` array, a fresh positive 63-bit `seed`, `max_tokens=1`, `ignore_eos=true`, zero temperature, unit top-p and repetition penalty, and zero min-p. Lightning adds no template or beginning token. Scoring uses no grammar, sampling penalties or prefix reuse. The server keeps its ordinary vocabulary validity check for the greedy draw. The client rejects disagreement with the raw maximum. DFlash2 can stay loaded. With one token remaining there is no position for a proposal.

The synchronized target writes one exclusive `<seed>.bin` containing three little-endian unsigned 64-bit integers (seed, prefix length, vocabulary size) and 202,048 little-endian FP32 logits. The HTTP response carries `muse_seed` and `muse_token`. The client checks the response, counts, snapshot and greedy ID. An existing file blocks the request. The client unlinks each new snapshot after reading or on failure. Stop on any error. After an interrupted run, stop the owned service, check the worker and listener have exited and inspect the private directory for late writes. Keep prompts and snapshots out of Git and release artifacts.

## Check scoring

- On the ordinary service, record the greedy token and top five log probabilities from three fixed raw text completions with `logprobs=5` and the same sampling settings. Stop that service. Encode the same strings without special tokens using the pinned tokenizer. Require exact prefix counts and greedy IDs and absolute log probability differences at most 0.001 from the scoring service.
- For an independent check, issue a separate raw request with a fresh seed and read its snapshot before removing it. Verify the header, exact length of 808,216 bytes, all finite values and agreement with the response. Normalize the full vector independently in FP64. Compare `score` on the same prefix for the top candidates and a token outside the first 20, to absolute error 0.00001.
- Include end-of-text in the requested targets. Check a prefix containing that token. Reject an empty array, noninteger IDs and IDs outside the vocabulary on both the client and the staged service. Check zero cached, proposed and accepted tokens and one completed token. A missing measurement fails the check.
