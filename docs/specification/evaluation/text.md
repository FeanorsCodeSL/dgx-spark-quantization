# Review text replies
[Evaluation](README.md) · [System specification](../README.md)

Use this check before a benchmark to see what the user actually receives.

1. Follow the [service setup](../../agents/verify.md#prerequisites-and-environment-setupteardown) and the [identity and text commands](../../agents/verify.md#fast-per-ticket--per-bug-live-checks). The [probe](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py) sends the supplied name without its own [identity check](../../adr/0500-served-name.md). Both Python probes read `VLLM_URL` including `/v1` and default to `http://localhost:8000/v1`.
2. Use a fresh transcript path under an existing writable directory. Each `POST /chat/completions` uses temperature 0, a 256-token limit and a 120-second timeout. The script records exceptions as failures and continues. It writes the file only after all four attempts. A write error can leave no usable transcript.
3. Check `RESPONSE` for 391 (17 × 23), Paris, Madrid and 4 (2 + 2), in order. Review latency, usage and any `ERROR`. The script looks for a case-insensitive substring in `content` plus `reasoning_content`. It ignores the separate `reasoning` field. A hidden answer or the digit 4 in 14 can satisfy the matcher. Require a correct visible answer for each question.

The [saved chat exchange](../../../runs/nemotron-3-nano-omni-30b-a3b/results/awq_ct_smoke.txt) illustrates length truncation and a retry. It covers one question and cannot establish a four-prompt pass.
