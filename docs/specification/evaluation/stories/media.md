# Check image, audio and video requests
[Evaluation](../README.md) · [User stories](../../stories.md)

Use this contract to distinguish a request failure from a response that needs review.

## User Stories

### Media inputs

#### MEDIA-01 — Identify which input failed

**Story.** As a model operator, I want a separate result for each input, so that I can see which kind of request needs attention.

- **AC1:** Given the three sample files and a running model, when I run the check, then I can see the verdict and reply or error for each input.
- **AC2:** Given an audio request that the server rejects, when the check finishes, then I can read the audio error alongside the image and video results.
- **AC3:** Given no arguments, when I start the check, then it shows the required inputs before downloading files.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| MEDIA-01 | AC1 | Media verdict review. Run the [authorized media check](../../../agents/verify.md#human-gated-full-sweeps), then [recount and inspect all three inputs](../media.md). Compare the [record with audio extras](../../../../runs/nemotron-3-nano-omni-30b-a3b/results/multimodal_smoke_audio_extra/multimodal_smoke.json). |
| MEDIA-01 | AC2 | Audio rejection. Inspect the [bare-image record](../../../../runs/nemotron-3-nano-omni-30b-a3b/results/multimodal_smoke/multimodal_smoke.json) for the audio HTTP error between two other verdicts. |
| MEDIA-01 | AC3 | Media usage. Run `python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py` and require usage on stderr and exit 2. |

These manual checks cover request handling. Saved records cannot establish current dependency support or correct descriptions.
