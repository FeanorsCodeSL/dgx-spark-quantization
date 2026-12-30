# Verification playbook

Use deterministic checks for integration and live checks to prove a changed behavior. Record the commands, selected cases, counts and limitations in the [local ticket](issue-tracker.md).

## Prerequisites and environment setup/teardown

Run from the repository root in Bash with Python 3.11+ and pytest. On Windows use Git Bash. The classifier and Muse tests need no GPU. For Qwen and Nemotron recipe self-tests, use an isolated Python environment with [the recipe dependencies](../../requirements.txt), pytest and the cached GPT-2 tokenizer for Nemotron. Check Python and tool versions before comparing measurements.

For live Muse work follow [the run index](../../runs/muse-glimmer-1.5-30b/README.md) for separate conversion and scoring environments and a CUDA-linked Lightning build. Use an authorized idle GPU and fresh local NVMe paths. Verify [Linux process limits](../specification/runtime/memory-guard.md#check-the-scope) on the Spark. Check whole-host memory independently. Reserve a free loopback port and allow up to ten minutes for the exact ID. Stop only the owned server and worker, then check the port and GPU. The Docker and vLLM examples below apply to Qwen and Nemotron.

One CPU-only setup that passes all three recipe checks uses Windows, Python 3.13.17, torch 2.9.1, llmcompressor 0.9.0, compressed-tensors 0.13.0, Transformers 4.57.3, datasets 4.4.1, chardet 5.2.0, lm-eval 0.4.11 and a cached GPT-2 tokenizer. Treat this as a compatibility example. The combination of llmcompressor 0.10.0 and compressed-tensors 0.14.0 hits a device-memory error in the Nemotron self-test without CUDA. A successful package check alone cannot confirm CPU compatibility.

For a vLLM service check use an authorized, idle Linux GPU host with NVIDIA Docker, a reviewed local model and image, curl and exclusive use of loopback port 18080. The [launcher](../../tools/serve_vllm_docker.sh) enables remote model code and host networking. Verify the source and local cache first. Stop if the port, device or output path is occupied. Reserve a fresh output directory in the probe shell.

For any vLLM build other than this Nemotron AWQ example, use its [model path, launch flags and served name](../specification/runtime/model-arguments.md) and its matching tokenizer throughout, including in the identity assertion, probes and benchmark command.

```bash
model="$PWD/artifacts/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-AWQ-INT4"
test -f "$model/config.json" || exit 1
out=$(mktemp -d "$PWD/artifacts/verify.XXXXXXXX") || exit 1
base=http://127.0.0.1:18080
```

Start the service in a separate terminal at the same root. Wait up to ten minutes for the expected model ID. Track the foreground process and container ID.

```bash
bash tools/serve_vllm_docker.sh "$PWD/artifacts/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-AWQ-INT4" \
  --host 127.0.0.1 --port 18080 --served-model-name nemotron-omni-awq-ct \
  --max-model-len 4096 --kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.55 --reasoning-parser nemotron_v3
```

On completion, failure or cancellation, interrupt only the owned foreground service and confirm its auto-removed container exited. Preserve compact redacted proof. Remove only disposable outputs whose ownership, resolved location and inactivity are certain. Protect source snapshots, other runs, published weights and shared caches. Report residue. Bound resource waits separately from execution and record queue time, elapsed time and peak and retained bytes.

## Fast per-ticket / per-bug live checks

Exercise only the affected surface. For an interface guard, each invocation below must print usage and exit 2 before starting any work. The classifier probe exercises a real packing choice and its layer-zero exception.

```bash
for script in tools/run_eval_full.sh tools/run_under_memcap.sh tools/serve_vllm_docker.sh; do
  rc=0
  message=$(bash "$script" 2>&1) || rc=$?
  [[ $rc == 2 && $message == *[Uu]sage:* ]] || exit 1
  echo "$script rejected missing arguments"
done
PYTHONPATH=runs/nemotron-3-nano-omni-30b-a3b/recipes python -B -c "from _classify import should_quantize as q; f=lambda i: q(f'language_model.model.layers.{i}.mlp.experts.gate_up_proj',(128,3712,2688)); print(f(5),f(0)); assert f(5) and not f(0)"
```

For Muse, select the affected `test_muse_*.py` files under [recipes](../../runs/muse-glimmer-1.5-30b/recipes/) with `python -B -m pytest -p no:cacheprovider -v`. Check the corresponding command with `--help` for exit 0 and no arguments for usage and exit 2. A local fixture cannot prove live inference. For guide changes check the [reader routes and evidence](../specification/run-management/stories/run.md#test-contract).

For Qwen and Nemotron, require the FP8 `[selftest] OK`, Qwen AWQ `[awq] roundtrip OK` or Nemotron `selftest OK` line and exit zero. Import the Qwen AWQ roundtrip directly because running that script also starts conversion. A Nemotron dry run loads the full source.

```bash
python -B runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py --selftest
PYTHONPATH=runs/qwen3.6-35b-distill/recipes python -B -c "from awq_gemm import roundtrip_test; roundtrip_test()"
HF_HUB_OFFLINE=1 python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py --selftest
```

For the running service, use the probe shell. Require the exact ID and four correct visible answers in the transcript. The script can count matches inside reasoning as passes, so inspect the final answers.

```bash
curl -fsS --max-time 10 "$base/v1/models" | python -B -c "import json,sys; assert json.load(sys.stdin)['data'][0]['id']=='nemotron-omni-awq-ct'" || exit 1
VLLM_URL="$base/v1" python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py nemotron-omni-awq-ct "$out/text.txt"
```

For a documentation ticket, give a fresh reader only the repository and the fixed questions. Record the paths opened from [AGENTS.md](../../AGENTS.md), answers within three links and live evidence for the described behavior. An unavailable prerequisite leaves the relevant proof outstanding.

For Qwen FP8, follow the [recipe limits](../specification/quantization/fp8-dynamic.md#limits) and the [run instructions](../../runs/qwen3.6-35b-distill/README.md#reproduce-a-build) independently. Both routes must lead to the same [runtime arguments](../specification/runtime/model-arguments.md) and image processor check. Compare the launch options with the [recorded comparison](../../runs/qwen3.6-35b-distill/REPORT.md#reproduce-the-comparison). Fail if either route requires an additional loader flag supported only by a source comment.

## Human-gated full sweeps

Get explicit authorization before changing a host, running a full conversion, large benchmark, multi-service or cluster sweep, or publishing. Linux conversion uses [the cgroup guard](../../tools/run_under_memcap.sh) with systemd and cgroup v2. Never substitute unguarded execution. Verify the source path and fresh destination first.

For Muse use the [run sequence](../../runs/muse-glimmer-1.5-30b/README.md#reproduce-a-build). Check an empty source fails before loading. Require [exact BF16 parity, output verification and matched selection](../specification/quantization/stories/fitq-muse.md#test-contract). Freeze the pilot before replies. Record [identity, placement, tools, context and drafting](../specification/runtime/stories/fitq-muse.md#test-contract) separately from the [paired no-draft comparison](../specification/evaluation/stories/fitq-muse.md#test-contract). Keep failed stages and missing measurements visible in the [report](../../runs/muse-glimmer-1.5-30b/REPORT.md). Only a physical 12 GB test can verify the hardware target.

For the [Windows comparison](../../runs/muse-glimmer-1.5-30b/README.md#compare-on-windows), run one service at a time. Verify the [scoring build](../specification/runtime/fitq-muse.md#check-scoring) and run a limited probe before each full multiple-choice task. Check [counts, filters and uncertainties](../specification/evaluation/results.md) and [task hashes](../specification/evaluation/fitq-muse.md#score-multiple-choice). Reconcile speed summaries with every request. For local package preparation check the [assistant pairing and card](../specification/run-management/stories/run.md#test-contract) and require a correct visible reply from the staged pair.

The following full checks require the authorized vLLM setup. The multimodal check downloads fixtures and needs working audio/video support. The benchmark requires `.venv/bin/lm_eval` or `LM_EVAL` and the model's tokenizer. Run `python3 --version` in the same shell before starting the driver. Its identity check needs that interpreter and can report an empty ID if it fails. The driver takes a root URL. The probes take a URL ending in `/v1`.

```bash
VLLM_URL="$base/v1" python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py nemotron-omni-awq-ct "$out/media"
VLLM_URL="$base" bash tools/run_eval_full.sh nemotron-omni-awq-ct "$model" "$out/full"
```

Check each media verdict and the actual answers. Inspect `full/run.log` for zero return codes for GSM8K, MMLU and ARC-Challenge plus fresh JSON, counts and correct model identity for every task. A successful wrapper exit alone is insufficient.

## Gate 1 deterministic checks reference

For a focused ticket parse changed scripts, run the exact affected tests with visible selection and check the listed documentation paths changed. For the classifier use `python -B -m pytest -p no:cacheprovider -v runs/nemotron-3-nano-omni-30b-a3b/recipes/test_module_classify.py`. Document any missing coverage. There is no compiled build or aggregate quality target.

The coordinator runs the complete sequence once per integrated wave before marking tickets done or starting dependent work. Use Bash with each failed command stopping the sequence. The inventory is 3 shell scripts, 23 Python files, 26 result JSON files and 291 pytest cases (63 classifier and 228 Muse). Reconcile additions and removals explicitly. On a host without pytest in the active interpreter the cached alternative is `uv run --offline --no-project --with pytest==9.2.0 --with packaging==26.2 --with pygments==2.20.0 python -B -m pytest -p no:cacheprovider -q runs`.

```bash
set -e
for script in tools/*.sh; do bash -n "$script"; echo "$script"; done
python -B -c "import ast,json,pathlib; root=pathlib.Path('runs'); scripts=list(root.rglob('*.py')); data=list(root.rglob('results/**/*.json')); assert scripts and data; [ast.parse(p.read_text(encoding='utf-8'),filename=str(p)) for p in scripts]; [json.loads(p.read_text(encoding='utf-8')) for p in data]; print(len(scripts),'Python files and',len(data),'JSON documents')"
python -B -m pytest -p no:cacheprovider -q runs
python scripts/docs/check_knowledge_base.py
git diff --check
git diff --cached --check
```

Require zero documentation findings. Use [enforcement](../DOCUMENTATION_GOVERNANCE.md#enforcement) to diagnose failures. Review new untracked paths separately.

No empty selection, timeout, skipped prerequisite or unexplained retry is a pass. Diagnose first. Reuse deterministic proof only for identical source including edits, fixtures, versions, flags, environment and prerequisites. Rerun affected checks and their dependents, or the whole gate when uncertain. Obtain fresh live evidence for Gate 2.
