# Prepare a release card
[Run management](../README.md) · [User stories](../../stories.md)

Use this contract to review a card locally before anyone publishes a model.

## User Stories

### Check a build

#### CARD-01 — Describe the right model

**Story.** As a publisher, I want to check a model's origin and loading instructions, so that readers can identify the build and its limits.

- **AC1:** Given a local card, when I compare it with its build profile, then I can confirm the source, credit, license reference and supported inputs.
- **AC2:** Given a card that describes a different format, when I compare it with the recipe, then I can identify the mismatch and stop before upload.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| CARD-01 | AC1 | **Card preflight**. Parse the YAML in each candidate card using the [local check](../model-card.md#flow). Compare all keys and values with the [profiles](../card-profiles.md), including the exact tag list and pipeline. Check the citation target, attribution, notice instructions and modality warnings. |
| CARD-01 | AC2 | **Card preflight**. Compare the format in each profile with its linked recipe's output configuration. Substitute `float-quantized` for Nemotron's `pack-quantized` on a disposable copy. Require the reviewer to flag the mismatch and withhold publication. |

These are manual checks. They do not prove package completeness, rights, live inference, account access or upload success.
