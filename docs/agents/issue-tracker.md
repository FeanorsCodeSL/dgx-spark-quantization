# Issue tracker

Use this page when opening, claiming or closing local work.

## Tracker

The repository tracks active work locally. The integration target is `main`. Treat GitHub issues, boards, Jira and Confluence as read-only unless the user explicitly authorizes the specific external action. Copy only a reference key or link into the plan.

## Plans

- `plans/<slug>/investigation.md` records the destination, choices, open decisions, evidence and exclusions. Put supporting notes in `research/` within that effort.
- `plans/<slug>/spec.md` owns the stories, verification matrix and agreed delivery scope.
- `plans/<slug>/issues/NN-<slug>.md` holds one ticket with its lane, status, dependencies, story IDs, verification contract and documents to update. Claim only when dependencies are done. Move from `Next` to `Doing` to `Done`, recording the task branch when claimed. Use [triage classifications](triage-labels.md) for exceptions.
- Keep delivery work separate from experiment evidence. `runs/` holds model-specific material. Use [run management](../specification/run-management/README.md) for the layout and [domain documents](domain.md) for durable contracts.

## Proof Bundles and pull requests

Attach reproducible commands, selection counts, outcomes, missing checks, redacted live evidence and review results to the local ticket. Follow the [verification playbook](verify.md). Keep large outputs and raw transcripts out of Git. Reconcile durable behavior, evidence and [decisions](domain.md) before deleting only the completed effort folder in its closing local commit.

Pushes, protected branch writes, opening or changing pull requests, merges, publication and remote changes require explicit authorization for the action. Never commit credentials or add an assistant as an author.
