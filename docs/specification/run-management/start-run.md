# Start a run
[Run management](README.md) · [System specification](../README.md)

Use the [run template](../../../templates/run/README.md) for a new base model. For another build of the same source, add a recipe in its existing run.

## Flow

1. In Bash at the repository root choose a short, distinctive lowercase name without the organization. Replace `example-35b` below.

   ```bash
   slug=example-35b
   (
     [[ "$slug" =~ ^[a-z0-9][a-z0-9.-]*$ ]] || exit 1
     target="runs/$slug"
     [[ ! -e "$target" && ! -L "$target" ]] || exit 1
     cp -R templates/run "$target"
   )
   ```

2. Confirm success and follow the copied links. In `runs/<slug>/README.md` identify the base repository and revision, architecture, total and active parameters, context, license reference and hardware. Describe relevant traits such as expert layout, attention, rotary positions, media encoders, extra prediction heads and custom code. Keep work plans under [plans](../../agents/issue-tracker.md).
3. Follow [Quantization](../quantization/README.md) to inspect the source, record its module inventory under `results/` and write `recipes/<scheme>.py` per build. Keep model-dependent exclusions, tensor names and loader adaptations in that recipe. Put reusable commands in `tools/` and portable guidance in `docs/`. Extract common helpers only when multiple recipes demonstrate the same need.
4. Choose a [fresh destination](artifacts.md) per build. Use [Runtime](../runtime/README.md) for memory limits and serving. Follow [Evaluation](../evaluation/README.md) to check responses before comparing each build with the same baseline. Fill the [report](../../../templates/run/REPORT.md) with measured settings, uncertainty, limitations and evidence links.
5. Link the run from the [model index](../../../README.md). Apply the [review triggers](../../DOCUMENTATION_GOVERNANCE.md#review-triggers) for every new command, source path or scheme. Check the [run contract](stories/run.md) and inspect `git status --short --untracked-files=all` before staging changes.

## Limits

The copy performs no conversion. Stop on a nonzero exit and inspect partial output before retrying. Use an exclusive destination because a concurrent writer can race the check.

## Decision

[One run per base](../../adr/0200-run-per-base.md) and [portable template](../../adr/0201-run-template.md) govern this procedure.
