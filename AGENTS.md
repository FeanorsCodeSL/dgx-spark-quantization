# DGX Spark Quantization agent guide

DGX Spark Quantization converts model weights and compares builds on a single DGX Spark. Use this router for agent work, [README.md](README.md) for the human overview and [CLAUDE.md](CLAUDE.md) for the Claude Code import.

## Route by need

| Need | Read first |
|---|---|
| Follow a model through the system | [System specification](docs/specification/README.md) |
| Create a run or prepare a model card | [Run management](docs/specification/run-management/README.md) |
| Inspect weights, choose a recipe or change packing | [Quantization](docs/specification/quantization/README.md) |
| Guard a process or serve a model | [Runtime](docs/specification/runtime/README.md) |
| Check responses or compare benchmark results | [Evaluation](docs/specification/evaluation/README.md) |
| Trace a score, warning or media result | [Qwen](runs/qwen3.6-35b-distill/REPORT.md) and [Nemotron](runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) |
| Reproduce Muse FITQ or check the 12 GB claim | [Commands](runs/muse-glimmer-1.5-30b/README.md), [measurements](runs/muse-glimmer-1.5-30b/REPORT.md#measurements) and [limits](runs/muse-glimmer-1.5-30b/REPORT.md#interpretation) |
| Find a guide or its sources and tests | [Documentation](docs/README.md) and [repository navigation map](docs/REPO_NAVIGATION_MAP.md) |
| Identify a source owner | [Implementation map](docs/specification/implementation.md) |
| Find shared rules or supporting material | [References](docs/specification/references.md) |
| Look up a term or decision | [Glossary](GLOSSARY.md) and [decision records](docs/adr/README.md) |
| Find a feature and its proof | [User stories](docs/specification/stories.md) |
| Add a recipe, locate the pages to update or diagnose a broken link | [Documentation governance](docs/DOCUMENTATION_GOVERNANCE.md) |

## Workflow

1. Before editing, read the owning capability's `README.md` and topic, the [engineering row for your change](docs/specification/engineering/README.md#your-change) and the records under the capability's `Architectural decisions`.
2. Before finishing a ticket, update the documents the [review triggers](docs/DOCUMENTATION_GOVERNANCE.md#review-triggers) name and run `python scripts/docs/check_knowledge_base.py`.

## Engineering standards

Read [Engineering](docs/specification/engineering/README.md) for setup, conventions and checks.

## Agent workflow

- [Issue tracker and plans](docs/agents/issue-tracker.md)
- [Triage classifications](docs/agents/triage-labels.md)
- [Domain terms, decisions and contracts](docs/agents/domain.md)
- [Verification playbook](docs/agents/verify.md)
