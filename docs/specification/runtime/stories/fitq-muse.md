# Check one local Muse build
[Runtime](../README.md) · [User stories](../../stories.md)

Use the [Muse procedure](../fitq-muse.md) to check which model answers, whether it can use a tool, how much text it can read and how likely each possible next token is.

## User Stories

### Local use

#### MUSE-01 — Run Muse with or without an assistant

**Story.** As someone with one graphics card, I want to try the original and smaller models on my machine and see when the assistant helps, which tools work and where answers start to fail.

- **AC1:** Given a local model and an idle card, when I start the service, then only this computer can reach it and I can see the model, memory budget and placement of its weights.
- **AC2:** Given a different model or a service left running by mistake, when I run the checks, then they stop before sending questions.
- **AC3:** Given the expected model, when I run the checks, then I can tell whether it answers visibly, asks for the right tool, uses the result and leaves the tool alone when appropriate. Both ordinary and streamed calls must work.
- **AC4:** Given a context limit, when I run retrieval checks, then I can see how many input and output tokens the model used and whether any input was lost.
- **AC5:** Given an optional assistant, when I run both modes, then I can compare their speeds and see whether the main model accepted any suggested tokens.

#### MUSE-02 — Compare the chances of possible next tokens

**Story.** As someone comparing answer choices, I want to see how likely each next piece of text is, even when the model would pick something else.

- **AC1:** Given my working model, when I prepare the scoring service, then I can still run the original service with the same files.
- **AC2:** Given a sequence of tokens and possible next tokens, when I ask for scores, then I get a probability for each choice and can tell which token the model would choose. This works even for an unlikely choice or the end of the text.
- **AC3:** Given an invalid token, a different model or a missing, outdated or inconsistent result, when I try to score the choices, then the comparison stops.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| MUSE-01 | AC1 | [Launch tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_serve.py) for BF16, FITQ, placement, draft and invalid endpoints. [Live setup](../fitq-muse.md#launch-one-build) for CUDA and the memory guard. |
| MUSE-01 | AC2 | [Probe tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_probe.py) for stale paths, wrong IDs and reply identity. [Live process check](../fitq-muse.md#probe-and-stop) for listener ownership. |
| MUSE-01 | AC3 | Probe tests for both round trips, fragmented streams, invalid arguments, wrong replay, hidden replies and unexpected calls. |
| MUSE-01 | AC4 | Probe tests for each length, a missing input token, absent usage and a length stop. |
| MUSE-01 | AC5 | Probe tests for missing proposals and measured acceptance. Compare [live evidence](../fitq-muse.md#read-the-evidence) with and without the paired assistant. |
| MUSE-02 | AC1 | [Stage tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_score_runtime.py) for source isolation, revision, dirty checkout, patch guards and destination reuse. [Build and launch separately](../fitq-muse.md#score-raw-prefixes). |
| MUSE-02 | AC2 | [Scoring tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_score_runtime.py) for exact IDs, end-of-text, unlikely tokens and full normalization. [Compare live probabilities](../fitq-muse.md#check-scoring). |
| MUSE-02 | AC3 | Scoring tests for invalid inputs, wrong identity, HTTP failure, prefix and draft counts, stale, malformed or nonfinite snapshots, greedy mismatches and cleanup. [Reject invalid IDs live](../fitq-muse.md#check-scoring). |

Offline fixtures establish request and response checks. Actual answers, speed, memory use and shutdown require a live run. Only measurements on a physical 12 GB card establish whether that card can serve the build.
