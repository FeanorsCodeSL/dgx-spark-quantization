# Domain documents

Use this page to place terms, decisions and product contracts for model runs and shared commands.

- Define shared vocabulary in the [glossary](../../GLOSSARY.md). Link to the owning definition from affected guides.
- Give each active decision one [record](../adr/README.md) under `docs/adr/NNNN-<slug>.md`. Apply the [replacement rules](../DOCUMENTATION_GOVERNANCE.md#principles).
- Keep delivery stories such as `US-01` and their verification matrix in the [local plan](issue-tracker.md#plans). For durable feature behavior use the [product contract index](../specification/stories.md).

## Stories and evidence

Store each feature under `docs/specification/<capability>/stories/<feature>.md`. Under `## User Stories`, group stable `#### PREFIX-NN — Title` headings under third-level headings. Write the story and numbered acceptance criteria in user language. Under `## Test contract`, map each story and criterion to a named test or reproducible manual check. State proof limits and missing coverage.

The [checker configuration](../knowledge-base.json) enables contracts and names each model’s recipe directory as a test root. Check each story ID against the [feature index](../specification/stories.md) when adding a criterion. The tests cite no story IDs, so the citation patterns are empty. Review proof against the source and [verification playbook](verify.md). For Muse, the [run contract](../specification/run-management/stories/run.md) connects the conversion, launch and scoring contracts to the [measured evidence](../../runs/muse-glimmer-1.5-30b/REPORT.md).
