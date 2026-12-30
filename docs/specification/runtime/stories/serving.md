# Serve a local build
[Runtime](../README.md) · [User stories](../../stories.md)

Use the [serving procedure](../serving.md) to check a model before committing time to benchmarks.

## User Stories

### Local model checks

#### SERVE-01 — Confirm the intended model responds

**Story.** As a model evaluator, I want to check which model is running and read its replies, so that I can catch a wrong or unresponsive service before measuring it.

- **AC1:** Given no model argument, when I run the launcher, then it prints usage and exits 2.
- **AC2:** Given an authorized host and a compatible local build, when I launch it with a name, then the local service reports that name and returns visible answers to the four test prompts.
- **AC3:** Given my foreground service, when I stop it, then its container disappears and its port closes.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| SERVE-01 | AC1 | [Missing arguments](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks) for `tools/serve_vllm_docker.sh` |
| SERVE-01 | AC2 | [Served identity and four prompts](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks) with manual review of the model path and final answers |
| SERVE-01 | AC3 | [Teardown](../serving.md#flow) with the owned container ID and port |

Only a live check establishes readiness and shutdown for the selected build and image. A model name alone cannot verify the weights. No automated lifecycle test covers container startup and removal.
