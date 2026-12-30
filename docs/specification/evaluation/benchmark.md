# Run the full benchmark
[Evaluation](README.md) · [System specification](../README.md)

Use the [driver](../../../tools/run_eval_full.sh) against one running model at a time. Follow the [service setup](../../agents/verify.md#prerequisites-and-environment-setupteardown) and [full-run command](../../agents/verify.md#human-gated-full-sweeps) for a complete example.

1. Match the [baseline conditions](../../adr/0502-baseline.md). Supply the exact served name, its reviewed local tokenizer directory and a fresh absolute output directory. Relative paths resolve from the calling directory. The harness uses the Hugging Face tokenizer with `trust_remote_code=True` and sends untokenized requests.
2. Set `VLLM_URL` to the server root without `/v1`. The default is `http://localhost:8000`. The driver defaults `PROJECT_DIR` to the parent of the script directory, `LM_EVAL` to `$PROJECT_DIR/.venv/bin/lm_eval`, `NUM_CONCURRENT` to 4 and `MAX_LENGTH` to 4096 for prompt plus generation.
3. Resolve preflight errors in order. Supply three arguments for exit 2, an executable harness for 3 and an existing tokenizer directory for 4. The driver creates task directories before it compares `data[0].id` from `/v1/models` with the requested name. A mismatch exits 5 before scoring. Check reachability and parsing too if the reported ID is empty. A match verifies only the [first advertised name](../../adr/0500-served-name.md).
4. Inspect the following tasks in order. The driver passes `--log_samples` for all three and leaves example counts to the harness. See [endpoint selection](../../adr/0501-scoring-endpoints.md).

   | Task | Harness and path | Request |
   |---|---|---|
   | `gsm8k` | `local-chat-completions` at `/v1/chat/completions` | Applies the chat template, generates up to 1024 tokens with temperature 0 and `top_p=1`. |
   | `mmlu` | `local-completions` at `/v1/completions` | Scores raw multiple-choice continuations by log likelihood. |
   | `arc_challenge` | `local-completions` at `/v1/completions` | Scores raw multiple-choice continuations by log likelihood. |

5. [Validate the output](results.md) before accepting the build. The driver saves each return code and continues after task errors. Its final summary can print successfully and `tee -a` can exit zero even when a benchmark fails. Retry into a new directory so an appended log and old summaries cannot mask a failure.
