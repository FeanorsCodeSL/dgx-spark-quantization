# Check a model's replies
[Evaluation](../README.md) · [User stories](../../stories.md)

Use this contract when checking whether a served build can answer simple questions.

## User Stories

### Text responses

#### TEXT-01 — Read the answer behind each verdict

**Story.** As a model operator, I want to see the response to each question, so that I can spot missing or incorrect answers.

- **AC1:** Given a responsive model, when I run the text check, then I can read all four questions, replies and verdicts in one file.
- **AC2:** Given a missing output argument, when I start the check, then it shows the required arguments before sending any prompts.

## Test contract

| Story | Criterion | Test |
|---|---|---|
| TEXT-01 | AC1 | Four visible answers. Run the [live text check](../../../agents/verify.md#fast-per-ticket--per-bug-live-checks) and inspect all four [responses](../text.md). Count only correct visible answers for acceptance. |
| TEXT-01 | AC2 | Text usage. Run `python -B runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py example` and require usage on stderr and exit 2. |

These are manual checks. A script pass alone cannot prove answer quality.
