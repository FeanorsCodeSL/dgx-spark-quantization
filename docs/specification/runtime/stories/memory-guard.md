# Limit a conversion's memory
[Runtime](../README.md) · [User stories](../../stories.md)

Use the [memory guard](../memory-guard.md) to check limits before loading weights.

## User Stories

### Guarded commands

#### CAP-01 — Check the limits before loading a model

**Story.** As a model builder, I want to limit how much memory a command can use, so that one conversion is less likely to stall the machine.

- **AC1:** Given an empty command line, when I run the guard, then it prints usage and exits 2.
- **AC2:** Given a machine without the required launcher, when I supply a command, then the guard refuses to start it and exits 1.
- **AC3:** Given a compatible Linux host and permission to start a guarded process, when I check the default limits inside it, then I see the requested memory, swap and task limits.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| CAP-01 | AC1 | [Missing arguments](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks) for `tools/run_under_memcap.sh` |
| CAP-01 | AC2 | [Missing systemd-run](../memory-guard.md#check-refusal) |
| CAP-01 | AC3 | [Scope limits](../memory-guard.md#check-the-scope) on an authorized host |

These manual checks cover rejection and the observed scope settings. They do not prove behavior under memory pressure or exercise both privilege paths on one host. No automated test covers those cases.
