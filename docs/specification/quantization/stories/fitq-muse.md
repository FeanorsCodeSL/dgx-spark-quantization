# Check and compress Muse text weights
[Quantization](../README.md) · [User stories](../../stories.md)

Use these criteria to check the [Muse text conversion](../fitq-muse.md).

## User Stories

### Check Muse and choose a text build

#### FITQ-01 — Check the original model

**Story.** As a model builder, I want to know whether the converter reads the intended model correctly before I start a long conversion.

- **AC1:** Given missing or altered model files, when I check the source, then I see a failure before inference starts.
- **AC2:** Given a complete source, when I compare the two readers, then I see whether they agree on the next token and its scores for short inputs and across the attention window.

#### FITQ-02 — Select a smaller model

**Story.** As a model builder, I want to keep the first conversion intact and measure what extra tuning changes so I can choose between the two builds.

- **AC1:** Given missing proof, unsafe memory settings, too little space or occupied output paths, when I request conversion, then the recipe refuses to overwrite a build or start packing.
- **AC2:** Given completed stages, when I continue, then the recipe checks their contents and refuses incomplete or changed weights.
- **AC3:** Given two verified builds, when I compare them, then tuning wins only with changed weights, closer predictions on the same held-out text and no increase in perplexity.
- **AC4:** Given a selected build, when I request its assistant, then I can tell whether the assistant matches that exact build.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| FITQ-01 | AC1 | [Checkpoint and index tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_parity.py). Check an invalid path with the CLI. |
| FITQ-01 | AC2 | [Boundary and logit tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_parity.py) and guarded [full-model parity](../fitq-muse.md#parity). |
| FITQ-02 | AC1 | [Guard tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_parity.py) and [plan, disk, collision and missing parity tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_build.py). |
| FITQ-02 | AC2 | [Resume and receipt tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_build.py) and [guarded conversion and healing](../fitq-muse.md#build). |
| FITQ-02 | AC3 | [Overlap and selection tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_build.py) and [paired reports](../fitq-muse.md#evidence). |
| FITQ-02 | AC4 | [Drafter tests](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_build.py) and [live pairing](../fitq-muse.md#build). |
