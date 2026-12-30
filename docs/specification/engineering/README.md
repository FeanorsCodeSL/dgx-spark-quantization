# Engineering
[System specification](../README.md)

Use this page to set up a checkout and choose checks for a change. See the [glossary](../../../GLOSSARY.md) for terms.

## What it owns

Engineering owns [dependency constraints](../../../requirements.txt), [Git exclusions](../../../.gitignore), the [documentation checker](../../../scripts/docs/check_knowledge_base.py), its [configuration](../../knowledge-base.json) and the [verification playbook](../../agents/verify.md). Find the owner of each script in the [implementation map](../implementation.md).

## Your change

| Your change | Rules to read | Done when |
|---|---|---|
| Any change | [Review triggers](../../DOCUMENTATION_GOVERNANCE.md#review-triggers) and [shared engineering, testing and host rules](../references.md#shared-engineering-rules) | Update the affected guides. Run the narrowest relevant check for a small change. For delivery, pass the [focused checks and integrated Gate 1](../../agents/verify.md#gate-1-deterministic-checks-reference). |
| Dependencies or shared rules | [Setup](../../agents/verify.md#prerequisites-and-environment-setupteardown) and [references](../references.md) | Check the resolved versions and exercise the affected command. Verify each shared link at the recorded revision. |
| Documentation or checker | [Enforcement](../../DOCUMENTATION_GOVERNANCE.md#enforcement) | Confirm the checker version matches the configuration and the check reports zero findings. For a documentation ticket, record the [fresh reader and live checks](../../agents/verify.md#fast-per-ticket--per-bug-live-checks). |
| Run layout or ignore rules | [Run management](../run-management/README.md) | Check the template in a disposable checkout. Use `git check-ignore -v` to confirm which rule excludes a sample weight file. |
| Recipe or test | [Quantization](../quantization/README.md) | Run the affected [recipe checks](../../agents/verify.md#fast-per-ticket--per-bug-live-checks). Check the selected cases and record any gaps. |
| Launcher, probe or benchmark | [Runtime](../runtime/README.md) and [Evaluation](../evaluation/README.md) | Exercise the affected interface and its failure path. Check [authorization and prerequisites](../../agents/verify.md#human-gated-full-sweeps) before a full run. |

## Conventions

- For the [local classifier check](../../../README.md#quick-start), use Python 3.11+ with pytest. Install pytest separately in an isolated environment with `python -m pip install pytest`. The [classifier tests](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/test_module_classify.py) exercise the selection helper. Recipe packing and loader compatibility need separate checks.
- For Muse, run the [offline checks](../../agents/verify.md#gate-1-deterministic-checks-reference) with Python 3.11+ and pytest. For live checks use separate [FITQ conversion](../quantization/fitq-muse.md#setup) and [scoring](../evaluation/fitq-muse.md#scoring-environment) environments, plus the [Lightning CUDA build](../runtime/fitq-muse.md#prepare-the-runtime).
- For a fresh Linux Qwen or Nemotron recipe environment, run the following from the repository root in Bash. Only `lm-eval==0.4.11` fixes an exact version. All other entries set minimum versions. Record the resolved versions when comparing builds.

  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install -r requirements.txt
  python -m pip check
  ```

- Keep model-independent launchers in `tools/`, reusable guidance in `docs/` and model-specific code and evidence in `runs/<slug>/`. Consider extracting a helper once three runs share the same behavior. Keep active work in [local plans](../../agents/issue-tracker.md#plans).
- Keep credentials, caches and virtual environments outside Git. Follow [run management](../run-management/README.md) for artifact placement and [evaluation](../evaluation/README.md) for evidence retention.
- Any contributor with read access can run the documentation check locally with Python and Git. It reads the checkout and prints findings without modifying the files. Use `--format json` for machine-readable output, `--config` to select a configuration file or `--version` to inspect the installed copy. See [enforcement](../../DOCUMENTATION_GOVERNANCE.md#enforcement) for the command and exit codes.

## Architectural decisions

- [0100 — Keep model-specific logic in its run](../../adr/0100-model-specific-logic.md)
- [0101 — Pin the evaluation harness](../../adr/0101-evaluation-dependency.md)
- [0102 — Check documentation directly in Gate 1](../../adr/0102-documentation-check.md)
- [0103 — Pin shared rules in one place](../../adr/0103-shared-rules.md)
