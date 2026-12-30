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

## Test contract

Run these manual checks in a disposable checkout. They cover layout and Git defaults only.

| Story | Criterion | Test |
|---|---|---|
| RUN-01 | AC1 | **Template copy**. Follow [step 1](../start-run.md#flow). Require exit 0, compare both directories with `diff -r templates/run runs/example-35b` and follow the local links at both depths. Verify `recipes/.gitkeep` and `results/.gitkeep`. |
| RUN-01 | AC2 | **Template copy**. Repeat step 1 unchanged. Require exit 1 and repeat the directory comparison. |
| RUN-01 | AC3 | **Output boundaries**. Require `git check-ignore artifacts/example/model.safetensors` to print the path and `git check-ignore runs/example-35b/results/build/results_example.json` to print nothing and exit 1. Verify `git ls-files artifacts` lists only the marker. |
