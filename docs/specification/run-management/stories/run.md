# Start a model run
[Run management](../README.md) · [User stories](../../stories.md)

Use this contract to check that a new run keeps model files separate from the work you share.

## User Stories

### Create a workspace

#### RUN-01 — Give a model its own workspace

**Story.** As a contributor, I want a place for a model's recipes and results, so that I can compare builds without disturbing another run.

- **AC1:** Given an unused model name, when I copy the template, then I can open the run guide and report and find both the recipes and results folders.
- **AC2:** Given a name already in use, when I repeat the guarded copy, then it stops and leaves the existing run unchanged.
- **AC3:** Given a model output and a benchmark result, when I check what Git ignores, then the weights stay local and I can share the result.

### Repeat a comparison

#### RUN-02 — Assess Muse on one graphics card

**Story.** As someone choosing a smaller model, I want one guide to repeat the run and see its costs, so that I can judge whether Muse meets my hardware and quality goals.

- **AC1:** Given the run guide, when I follow the instructions, then I can find the exact source, setup, conversion, launch and comparison commands and tell where my files stay private.
- **AC2:** Given a reported result, when I check its evidence, then I can see the device, time and memory costs, what the test covers and which numbers are estimates.
- **AC3:** Given the 12 GB goal, when I review the results, then I can tell which checks pass, fail or lack measurements for memory, long inputs, tools and answer quality.
- **AC4:** Given the tuned model and its optional assistant, when I prepare the package, then I can verify that the assistant matches the model and find the sources and terms for both.

## Test contract

Use a disposable checkout for template checks. Run evidence review checks the documentation against recorded observations. Actual hardware, conversion and answer quality require separate live proof.

| Story | Criterion | Test |
|---|---|---|
| RUN-01 | AC1 | **Template copy**. Follow [step 1](../start-run.md#flow). Require exit 0, compare both directories with `diff -r templates/run runs/example-35b` and follow the local links at both depths. Verify `recipes/.gitkeep` and `results/.gitkeep`. |
| RUN-01 | AC2 | **Template copy**. Repeat step 1 unchanged. Require exit 1 and repeat the directory comparison. |
| RUN-01 | AC3 | **Output boundaries**. Require `git check-ignore artifacts/example/model.safetensors` to print the path and `git check-ignore runs/example-35b/results/build/results_example.json` to print nothing and exit 1. Verify `git ls-files artifacts` lists only the marker. |
| RUN-02 | AC1 | **Run evidence review**. Start at [AGENTS.md](../../../../AGENTS.md). Locate the [run guide](../../../../runs/muse-glimmer-1.5-30b/README.md) and each command within three links. Check that the local card and weights are ignored and the report and compact results are trackable. |
| RUN-02 | AC2 | Trace the [Spark report](../../../../runs/muse-glimmer-1.5-30b/REPORT.md) to [preflight](../../../../runs/muse-glimmer-1.5-30b/results/preflight.json), [shard data](../../../../runs/muse-glimmer-1.5-30b/results/measurements.json), [build and selection](../../../../runs/muse-glimmer-1.5-30b/results/build.json), [live checks](../../../../runs/muse-glimmer-1.5-30b/results/behavior.json) and [paired answers](../../../../runs/muse-glimmer-1.5-30b/results/paired.json). Match input lengths, digests, peak bytes, wall time and storage, retrieval, drafting and scores to the correct test. Check [build provenance](../../quantization/stories/fitq-muse.md#test-contract). Review [RTX 5090](../../../../runs/muse-glimmer-1.5-30b/REPORT.md#rtx-5090) separately for throughput, memory scope and [task metrics](../../evaluation/results.md). |
| RUN-02 | AC3 | Read the [limits](../../../../runs/muse-glimmer-1.5-30b/REPORT.md#interpretation). Compare claims with the [runtime](../../runtime/stories/fitq-muse.md#test-contract) and [scoring](../../evaluation/stories/fitq-muse.md#test-contract) contracts. Reject hardware claims from simulated limits and retention claims without a complete paired comparison. |
| RUN-02 | AC4 | Follow the [Muse profile](../card-profiles.md#muse-glimmer-15-30b-fitq) and [card preflight](card.md#test-contract). Reject an assistant pinned to other weights, missing component notices or a second runnable build in the package. |
