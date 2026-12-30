# Documentation governance

The rules every page of this repository follows, the documents each kind of change updates, where each kind of fact is kept, and the check that enforces them.

## Principles

1. **One hand-edited home per fact.** A page links to the page that owns a fact instead of restating it.
2. **Two registers.** [README.md](../README.md) and the story sentences and acceptance criteria of the product contracts are written for the user. Every other page is written for agents. Give exact paths, symbols, commands and values.
3. **Scope first.** The first lines of a page say what it owns and when to read it.
4. **Current truth only.** Outside `docs/adr/`, `CHANGELOG.md` and `plans/`, a page describes the system as it is, in the present tense, with no earlier behavior, work status, unbuilt work or dates.
5. **The code is the authority.** A statement that contradicts the code, configuration or tests is corrected. Code that looks wrong is described as it behaves and reported as a finding with its location and effect. Keep documentation changes separate from product fixes.
6. **Every decision behind today's behavior has a record** in [docs/adr/](adr/README.md). Work history gets none, and a decision about unbuilt work stays in its plan. If the reason is unknown, end the decision paragraph with `The reason for this choice was not recorded.` A superseded record is deleted once its replacement summarizes what was rejected and why and every link points to the replacement. Record numbers are never reused.

## Review triggers

Apply every matching row in the same change.

| Change | Documents to update |
|---|---|
| A new recipe command | Update the [Quantization](specification/quantization/README.md) topic, behavior, source, outcomes, surface and decisions. Link the new topic under `Topics` and update `Where to change it`. Add the [feature contract and index entry](specification/stories.md), [source mapping](specification/implementation.md), [navigation row](REPO_NAVIGATION_MAP.md), model index, [recipe choice](../README.md#choose-a-model) and [verification procedure](agents/verify.md). |
| A model, output layout or release step | [Run management](specification/run-management/README.md), [model index](../README.md#choose-a-model), affected run guide, [card profiles](specification/run-management/card-profiles.md), [test roots](knowledge-base.json), [verification inventory](agents/verify.md#gate-1-deterministic-checks-reference) and applicable templates |
| A pilot measurement or estimate | Link the run report to the reviewed evidence and reproduction procedure. Distinguish estimates, device limits, observed failures and measurements on the target hardware. Update [Evaluation](specification/evaluation/README.md) and the [verification inventory](agents/verify.md#gate-1-deterministic-checks-reference). |
| A measured build, task or media check | [Evaluation](specification/evaluation/README.md), the affected model report and its evidence links |
| A process limit or serving option | [Runtime](specification/runtime/README.md) and [verification playbook](agents/verify.md) |
| Dependencies, shared rules or check configuration | [Engineering](specification/engineering/README.md), [references](specification/references.md) and [verification playbook](agents/verify.md) |
| A behavior or rule of a capability | The capability's topic, and `How it behaves` and `Outcomes to preserve` in its `README.md` |
| An entry point added, changed or removed (route, command, screen, event) | The `Surface` table of the owning capability |
| A new source folder or file | A row in [implementation.md](specification/implementation.md) and in [REPO_NAVIGATION_MAP.md](REPO_NAVIGATION_MAP.md) |
| A new capability | Its folder and `README.md`, a row in the [capability list](specification/README.md#capabilities), its source and navigation rows, [documentation routes](README.md) and [agent routes](../AGENTS.md) |
| A new or changed term | [GLOSSARY.md](../GLOSSARY.md) |
| A decision that explains today's behavior | A record in `docs/adr/`, listed in [docs/adr/README.md](adr/README.md) and under the capability's `Architectural decisions` |
| A user-facing behavior, when `user_facing` is true in `docs/knowledge-base.json` | The feature's product contract and its row in [user stories](specification/stories.md) |
| A verification command or live check | [docs/agents/verify.md](agents/verify.md) |
| A kind of change this table does not name | A new row in this table |

## Ownership

| Kind of fact | Owning location |
|---|---|
| What a capability owns, how it behaves, its entry points and the outcomes to preserve | The capability's `README.md` and topics under [docs/specification/](specification/README.md) |
| Which capability owns a source path | [implementation.md](specification/implementation.md) |
| Model identity and architecture | [Qwen](../runs/qwen3.6-35b-distill/README.md), [Nemotron](../runs/nemotron-3-nano-omni-30b-a3b/README.md) and [Muse](../runs/muse-glimmer-1.5-30b/README.md) run indexes |
| Release metadata, credit and citations | [Card profiles](specification/run-management/card-profiles.md) |
| Measured results | The affected run report and the original files in its `results/` directory |
| Terms | [GLOSSARY.md](../GLOSSARY.md) |
| Why the system behaves as it does | [docs/adr/](adr/README.md) |
| Conventions and the rules to read for a change | [Engineering](specification/engineering/README.md) |
| User stories and acceptance criteria, when `user_facing` is true | The product contracts indexed in [user stories](specification/stories.md) |
| Tracker, triage and verification procedure | [docs/agents/domain.md](agents/domain.md), [issue-tracker.md](agents/issue-tracker.md), [triage-labels.md](agents/triage-labels.md) and [verify.md](agents/verify.md) |
| Live external state including hosts, installed versions, deployments, third-party services | The pages listed under `external_state` in `docs/knowledge-base.json`, each with a `Last verified: YYYY-MM-DD` line |

## Enforcement

[Gate 1](agents/verify.md#gate-1-deterministic-checks-reference) runs `python scripts/docs/check_knowledge_base.py` from the repository root using [the configuration](knowledge-base.json). The [checker](../scripts/docs/check_knowledge_base.py) exits 0 on success, 1 for findings and 2 for configuration errors. A broken relative link reports `KB-LINK` with the source file, line and target. Correct the link or restore its target, then rerun the command.

It checks Markdown form, links, anchors, reachability, router and capability structure, topic breadcrumbs, source mapping, decision records, contracts, configured story citations, history, external verification dates and links to generated pages. Reviewers verify claims, proof limits and completeness against source, tests and saved measurements. Check every reported score, standard error and difference against the [result files](specification/evaluation/results.md). A working link alone cannot validate a number.
