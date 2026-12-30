# Check documentation directly in Gate 1

The repository has no aggregate quality command. Vendor the checker unchanged and invoke it directly in Gate 1 so that a broken guide fails the integrated checks with a file and line to repair. Keep repository-specific rules in the configuration so the checker stays comparable to its master copy.

Governs [Engineering](../specification/engineering/README.md), [Gate 1](../agents/verify.md#gate-1-deterministic-checks-reference), the [checker](../../scripts/docs/check_knowledge_base.py) and its [configuration](../knowledge-base.json).
