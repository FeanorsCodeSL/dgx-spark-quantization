import hashlib
import json
from types import SimpleNamespace

import pytest

import muse_likelihood as likelihood


class Tokens:
    def __init__(self, encoding):
        self.encoding = encoding

    def encode(self, text, *, add_special_tokens):
        ids = self.encoding[text]
        return SimpleNamespace(ids=[0, *ids] if add_special_tokens else ids)


class Probabilities:
    def __init__(self, table):
        self.table = table
        self.lookups = []

    def score(self, prefix, targets):
        row = self.table[tuple(prefix)]
        self.lookups.append((tuple(prefix), frozenset(targets)))
        return {key: row[key] for key in targets if key in row}, max(row, key=row.get)


def request(context, choice, task="arc_challenge"):
    return SimpleNamespace(request_type="loglikelihood", task_name=task, args=(context, choice))


def test_shared_prefixes_preserve_duplicates_order_sums_and_greedy_flags():
    tokenizer = Tokens({"Q": [8], "Q a": [8, 1], "Q at": [8, 1, 2], "Q ax": [8, 1, 3],
                        "Q by": [8, 4, 5], "R": [9], "R c": [9, 6]})
    scorer = Probabilities({(8,): {1: -0.5, 4: -3}, (8, 1): {2: -1.5, 3: -0.25},
                            (8, 4): {5: -0.25}, (9,): {6: -27, 7: -0.5}})
    requests = [request("Q", " at"), request("R", " c"), request("Q", " ax"),
                request("Q", " by"), request("Q", " a"), request("Q", " ax")]

    results = likelihood.score_requests(requests, "arc_challenge", tokenizer, scorer)

    assert results == [(-2, False), (-27, False), (-0.75, True), (-3.25, False), (-0.5, True), (-0.75, True)]
    assert len(scorer.lookups) == 4
    assert ((8,), {1, 4}) in scorer.lookups
    assert ((8, 1), {2, 3}) in scorer.lookups


def test_trailing_whitespace_scores_as_part_of_the_jointly_encoded_choice():
    tokenizer = Tokens({"Q": [1], "Q \t": [1, 3], "Q \tA": [1, 2], "A": [4]})
    scorer = Probabilities({(1,): {2: -0.0625}})
    assert likelihood.score_requests([request("Q \t", "A")], "arc_challenge", tokenizer, scorer) == [
        (-0.0625, True)
    ]


def test_long_run_preserves_every_choice_and_reports_each_subject(capsys):
    tokenizer = Tokens({"Q": [1], "Q A": [1, 2]})
    scorer = Probabilities({(1,): {2: -1}})
    requests = [request("Q", " A", "mmlu_anatomy") for _ in range(133)]
    requests.append(request("Q", " A", "mmlu_astronomy"))
    assert likelihood.score_requests(requests, "mmlu", tokenizer, scorer) == [(-1, True)] * 134
    progress = capsys.readouterr().err
    assert "mmlu_anatomy 133/133" in progress and "mmlu_astronomy 1/1" in progress


@pytest.mark.parametrize("prefix,whole", [([1], [3, 2]), ([], [1, 2]), ([1], [1])])
def test_changed_prefix_or_empty_tokens_stop_before_scoring(prefix, whole):
    with pytest.raises(ValueError, match="boundary"):
        likelihood.score_requests([request("Q", " A")], "arc_challenge",
                                  Tokens({"Q": prefix, "Q A": whole}), Probabilities({}))


@pytest.mark.parametrize("row", [{3: -1}, {2: float("nan")}, {2: float("-inf")}, {2: 0.1}])
def test_missing_or_invalid_target_probability_stops_scoring(row):
    with pytest.raises(ValueError, match="Invalid"):
        likelihood.score_requests([request("Q", " A")], "arc_challenge",
                                  Tokens({"Q": [1], "Q A": [1, 2]}), Probabilities({(1,): row}))


def test_unrequested_subject_stops_before_scoring():
    with pytest.raises(ValueError, match="Unexpected requests"):
        likelihood.score_requests([request("Q", " A", "mmlu_anatomy")], "mmlu_abstract_algebra",
                                  Tokens({}), Probabilities({}))


def harness_result(task, limit=None):
    counts = likelihood.TASKS[task]
    raw = {
        "lm_eval_version": "0.4.11",
        "config": {"limit": limit, "bootstrap_iters": 100000, "random_seed": 0, "torch_seed": 1234,
                   "numpy_seed": 1234, "fewshot_seed": 1234, "model_args": "PRIVATE"},
        "n-shot": dict.fromkeys(counts, 0),
        "n-samples": {},
        "samples": {},
        "versions": dict.fromkeys(counts, 1.0),
        "results": {},
        "pretty_env_info": "PRIVATE",
    }
    row = {"acc,none": 0.5, "acc_stderr,none": 0.01, "alias": "PRIVATE"}
    if task == "arc_challenge":
        row.update({"acc_norm,none": 0.625, "acc_norm_stderr,none": 0.02})
    if task == "mmlu":
        raw["results"][task] = row.copy()
        raw["versions"][task] = 2
    for name, original in counts.items():
        effective = min(limit, original) if limit else original
        raw["n-samples"][name] = {"original": original, "effective": effective}
        raw["results"][name] = row.copy()
        choices = ["PRIVATE"] * 4
        raw["samples"][name] = [
            {"doc_id": index, "doc": {"choices": {"text": choices}}, "arguments": choices,
             "resps": choices, "filtered_resps": choices, "doc_hash": f"d{index}", "prompt_hash": "p",
             "target_hash": "t"} for index in range(effective)
        ]
    return raw


def test_full_mmlu_keeps_weighted_result_and_all_subject_counts():
    raw = harness_result("mmlu")
    raw["results"]["mmlu"]["acc,none"] = 0.65
    result = likelihood.aggregate(raw, "mmlu", None)
    assert result["total"] == 14042 and result["scope"] == "full"
    assert len(result["n-samples"]) == len(result["task_hashes"]) == 57
    assert result["results"]["mmlu"] == {"acc,none": 0.65, "acc_stderr,none": 0.01}
    assert result["n-samples"]["mmlu_professional_law"] == {"original": 1534, "effective": 1534}


def test_full_arc_keeps_raw_and_normalized_scores_and_strips_private_fields():
    result = likelihood.aggregate(harness_result("arc_challenge"), "arc_challenge", None)
    assert result["total"] == 1172 and result["scope"] == "full"
    assert result["results"]["arc_challenge"] == {
        "acc,none": 0.5, "acc_stderr,none": 0.01, "acc_norm,none": 0.625, "acc_norm_stderr,none": 0.02,
    }
    assert "PRIVATE" not in json.dumps(result)
    assert "samples" not in result


@pytest.mark.parametrize("task,limit,total", [("mmlu", 2, 114), ("arc_challenge", 2, 2),
                                              ("mmlu_abstract_algebra", None, 100)])
def test_limits_and_single_subject_are_probes_with_ordered_harness_hashes(task, limit, total):
    result = likelihood.aggregate(harness_result(task, limit), task, limit)
    assert result["scope"] == "probe" and result["total"] == total
    if limit == 2:
        assert set(result["task_hashes"].values()) == {hashlib.sha256(b"d0ptd1pt").hexdigest()}


def test_one_question_probe_preserves_unavailable_standard_errors():
    raw = harness_result("arc_challenge", 1)
    raw["results"]["arc_challenge"].update({"acc_stderr,none": "N/A", "acc_norm_stderr,none": "N/A"})
    result = likelihood.aggregate(raw, "arc_challenge", 1)
    assert result["results"]["arc_challenge"]["acc_norm_stderr,none"] == "N/A"


def test_replacing_a_subject_with_equal_size_unknown_task_cannot_pass():
    raw = harness_result("mmlu", 2)
    for key in ("n-shot", "n-samples", "versions", "samples", "results"):
        raw[key]["mmlu_unknown"] = raw[key].pop("mmlu_anatomy")
    with pytest.raises(ValueError, match="requested"):
        likelihood.aggregate(raw, "mmlu", 2)


@pytest.mark.parametrize("fault", ["wrong_total", "truncated_rows", "repeated_question", "missing_choice",
                                   "wrong_shots", "bad_metric", "wrong_harness", "task_version", "seed"])
def test_invalid_results_cannot_be_published_as_a_full_run(fault):
    task = "arc_challenge"
    raw = harness_result(task)
    if fault == "wrong_total":
        raw["n-samples"][task]["effective"] -= 1
    elif fault == "truncated_rows":
        raw["samples"][task].pop()
    elif fault == "repeated_question":
        raw["samples"][task][1]["doc_id"] = 0
    elif fault == "missing_choice":
        raw["samples"][task][1]["filtered_resps"] = ["PRIVATE"] * 3
    elif fault == "wrong_shots":
        raw["n-shot"][task] = 5
    elif fault == "bad_metric":
        raw["results"][task]["acc_norm,none"] = float("nan")
    elif fault == "wrong_harness":
        raw["lm_eval_version"] = "0.4.10"
    elif fault == "task_version":
        raw["versions"][task] = 2
    elif fault == "seed":
        raw["config"]["random_seed"] = 42
    with pytest.raises(ValueError):
        likelihood.aggregate(raw, task, None)


def test_cli_rejects_wrong_task_invalid_limit_and_overwrite_before_live_imports(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("unchanged", encoding="utf-8")
    args = ["--model", "muse", "--tokenizer", str(tmp_path), "--exchange", str(tmp_path),
            "--url", "http://127.0.0.1:8080/v1", "--output", str(output), "--task"]
    for options in (["gsm8k"], ["mmlu", "--limit", "0"]):
        with pytest.raises(SystemExit) as exc:
            likelihood.main([*args, *options])
        assert exc.value.code == 2
    assert likelihood.main([*args, "mmlu"]) == 1
    assert output.read_text(encoding="utf-8") == "unchanged"


def test_cli_rejects_linked_exchange_before_opening_model(tmp_path, capsys):
    actual = tmp_path / "private"
    actual.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(actual, target_is_directory=True)
    output = tmp_path / "scores.json"
    assert likelihood.main(["--model", "muse", "--tokenizer", str(tmp_path), "--exchange", str(link),
                            "--url", "http://127.0.0.1:8080/v1", "--output", str(output), "--task", "mmlu"]) == 1
    assert "exchange directory" in capsys.readouterr().err
    assert not output.exists() and not list(actual.iterdir())
