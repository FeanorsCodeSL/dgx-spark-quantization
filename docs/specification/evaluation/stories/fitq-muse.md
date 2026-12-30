# Compare Muse answers on the same questions
[Evaluation](../README.md) · [User stories](../../stories.md)

Use this contract to check the paired generation pilot and the separate multiple-choice measurements.

## User Stories

### Matched answers

#### MATCH-01 — Compare the smaller model with the original

**Story.** As a model reviewer, I want both builds to answer the same questions under the same conditions, so I can tell which answers change and how much confidence to place in the result.

- **AC1:** Given the source questions and the texts for preparing the smaller model, when I select the pilot, then I can repeat the selection and see how many overlapping questions were skipped.
- **AC2:** Given a missing, repeated or changed question, different settings or the wrong model, when I try to compare the runs, then I get an error instead of a score.
- **AC3:** Given completed runs, when I inspect the comparison, then I can see which visible answers were correct, missing, malformed or cut short. Private reasoning cannot earn credit.
- **AC4:** Given matching results, when I compare the scores, then I can see the change and its uncertainty for each task and the average. A zero original score leaves the percentage retained undefined.

#### MATCH-02 — Compare full multiple-choice results

**Story.** As a model reviewer, I want Muse to take the same multiple-choice tests as the other builds, so I can compare their scores on the same questions.

- **AC1:** Given an answer with several words, when the test scores it, then every part of that answer counts, including words the model would have been unlikely to choose.
- **AC2:** Given a changed question boundary or an incomplete answer score, when I run the test, then scoring stops without publishing a result.
- **AC3:** Given a full run, when I read the summary, then I can check the question counts, all 57 MMLU subjects, both ARC-Challenge scores and their uncertainty without seeing private questions or replies.
- **AC4:** Given a limited run or one subject, when I inspect the result, then I can see that it is a probe. A missing subject or answer blocks a full result.

## Test contract

Run `python -B -m pytest -p no:cacheprovider -v runs/muse-glimmer-1.5-30b/recipes/test_muse_eval.py runs/muse-glimmer-1.5-30b/recipes/test_muse_likelihood.py`. The [pilot](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_eval.py) and [likelihood](../../../../runs/muse-glimmer-1.5-30b/recipes/test_muse_likelihood.py) tests use local fixtures.

| Story | Criterion | Test |
|---|---|---|
| MATCH-01 | AC1 | `test_screening_reads_plain_text_and_chat_records_from_both_fitq_splits`, `test_freeze_filters_normalized_substring_and_preserves_deterministic_order`, `test_freeze_rejects_duplicate_ids_and_insufficient_eligible_rows`, `test_freeze_excludes_other_mmlu_pro_categories_and_keeps_option_order` |
| MATCH-01 | AC2 | `test_changed_prompt_or_script_prevents_using_manifest`, `test_run_rejects_wrong_server_before_sending_prompts`, `test_compare_rejects_unpaired_or_failed_samples`, `test_compare_rejects_different_launch_conditions`, `test_compare_rejects_different_generation_limits` |
| MATCH-01 | AC3 | `test_scores_visible_final_answers_only`, `test_truncated_visible_answer_counts_wrong`, `test_cli_runs_both_models_and_writes_only_compact_paired_evidence` |
| MATCH-01 | AC4 | `test_paired_resampling_keeps_pairs_and_strata_and_marks_undefined_ratios`, `test_zero_mean_and_zero_resample_denominators_are_undefined`, `test_cli_runs_both_models_and_writes_only_compact_paired_evidence` |
| MATCH-02 | AC1 | `test_shared_prefixes_preserve_duplicates_order_sums_and_greedy_flags`, `test_trailing_whitespace_scores_as_part_of_the_jointly_encoded_choice`, `test_long_run_preserves_every_choice_and_reports_each_subject` |
| MATCH-02 | AC2 | `test_changed_prefix_or_empty_tokens_stop_before_scoring`, `test_missing_or_invalid_target_probability_stops_scoring` |
| MATCH-02 | AC3 | `test_full_mmlu_keeps_weighted_result_and_all_subject_counts`, `test_full_arc_keeps_raw_and_normalized_scores_and_strips_private_fields` |
| MATCH-02 | AC4 | `test_limits_and_single_subject_are_probes_with_ordered_harness_hashes`, `test_replacing_a_subject_with_equal_size_unknown_task_cannot_pass`, `test_invalid_results_cannot_be_published_as_a_full_run` |

For live proof, follow the [pilot commands](../fitq-muse.md#commands). Check the official scorer with the frozen rows, match the advertised IDs and reconcile the raw visible replies with all 48 pairs and the reported percentages. Offline fixtures establish neither live engine compatibility nor model quality.

For [likelihood scoring](../fitq-muse.md#score-multiple-choice), verify a small probe on each task against the local scoring service. Compare the full task hashes, counts, metrics and errors to the [archive settings](../results.md) before reporting differences.
