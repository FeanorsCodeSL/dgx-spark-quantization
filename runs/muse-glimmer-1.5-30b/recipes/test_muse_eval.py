import gzip
import hashlib
import json
from collections import namedtuple
from types import SimpleNamespace

import pytest

import muse_eval as pilot


URL = "http://127.0.0.1:8080"
TABLES = "a" * 64


class StrictChecker:
    InputExample = namedtuple("InputExample", "key instruction_id_list prompt kwargs")

    @staticmethod
    def test_instruction_following_strict(item, prompt_to_response):
        assert item.instruction_id_list == ["punctuation:no_comma"]
        assert item.kwargs == [{}]
        return SimpleNamespace(follow_all_instructions="," not in prompt_to_response[item.prompt])


def instruction(key):
    return {"key": key, "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}],
            "prompt": f"Reply without commas, case {key}."}


def choice(answer, finish="stop"):
    return {"message": {"role": "assistant", "content": answer, "reasoning_content": "#### 1,000"},
            "finish_reason": finish}


def reply(model, answer):
    return {
        "model": model,
        "choices": [choice(answer)],
        "usage": {"prompt_tokens": 23, "completion_tokens": 7, "total_tokens": 30},
        "timings": {"draft_proposed_tokens": 0, "draft_accepted_tokens": 0, "decode_tok_per_s": 12.5},
    }


def launch(build):
    return {
        **pilot.ENGINE,
        "base_url": URL,
        "model": "muse-" + build,
        "format": build,
        "context": 4096,
        "weights_sha256": ("b" if build == "bf16" else "c") * 64,
        "host_embed": build == "fitq",
        "max_vram": "11g",
    }


@pytest.fixture
def manifest():
    rows = {
        "gsm8k": [{"question": f"Math example {i}?", "answer": "#### 1000"} for i in range(16)],
        "ifeval": [instruction(i) for i in range(16)],
        "mmlu_pro": [
            {"question": f"Computer problem {i}?", "question_id": i, "options": ["RAM", "CPU"],
             "category": "computer science", "answer": "B", "answer_index": 1}
            for i in range(16)
        ],
    }
    inputs = {"protocol": pilot.protocol(4096, TABLES), "screening": {}, "items": []}
    for task, records in rows.items():
        items, screening = pilot.select(task, records, "")
        inputs["items"].extend(items)
        inputs["screening"][task] = screening
    return {**inputs, "manifest_sha256": pilot.digest(inputs)}


def samples(manifest, build):
    answers = {"gsm8k": "#### 1000", "ifeval": "Yes", "mmlu_pro": "Answer: B"}
    return {
        "manifest_sha256": manifest["manifest_sha256"], "protocol": manifest["protocol"],
        "hardware": "GB10", "launch": launch(build),
        "samples": [
            {**pilot.identity(item), "response": reply("muse-" + build, answers[item["task"]])}
            for item in manifest["items"]
        ],
    }


def test_screening_reads_plain_text_and_chat_records_from_both_fitq_splits(tmp_path, monkeypatch):
    root = tmp_path / "fitq" / "text"
    root.mkdir(parents=True)
    pins = {}
    for name in ("default_calib.jsonl.gz", "default_eval.jsonl.gz"):
        path = root / name
        with gzip.open(path, "wt", encoding="utf-8") as file:
            print(json.dumps({"text": f"{name} RAW\n\tAnchor"}), file=file)
            print(json.dumps({"messages": [{"content": "FIRST"}, {"content": "Last"}]}), file=file)
        pins[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(pilot, "CORPORA", pins)
    corpus, counts = pilot.corpus_text(tmp_path)
    assert counts == {"default_calib.jsonl.gz": 2, "default_eval.jsonl.gz": 2}
    for name in pins:
        assert f"{name} raw anchor" in corpus
    assert corpus.count("first") == corpus.count("last") == 2
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pilot.corpus_text(tmp_path)


def test_freeze_filters_normalized_substring_and_preserves_deterministic_order():
    rows = [instruction(i) for i in range(17)]
    selected, _ = pilot.select("ifeval", rows, "")
    overlap = selected[0]["prompt"].upper().replace(" ", "\n\t").replace("A", "Ａ")
    screened, counts = pilot.select("ifeval", rows, pilot.normalize(f"Context: {overlap} More"))
    assert counts["skipped"]["overlap"] == 1
    assert screened[:-1] == selected[1:]
    assert screened == pilot.select("ifeval", list(reversed(rows)), pilot.normalize(overlap))[0]
    assert len(screened) == 16 and selected[0] not in screened


def test_freeze_rejects_duplicate_ids_and_insufficient_eligible_rows():
    rows = [instruction(i) for i in range(16)]
    with pytest.raises(ValueError, match="Duplicate ID"):
        pilot.select("ifeval", rows + [rows[0]], "")
    with pytest.raises(ValueError, match="Fewer than"):
        pilot.select("ifeval", rows, pilot.normalize(rows[3]["prompt"]))


def test_freeze_excludes_other_mmlu_pro_categories_and_keeps_option_order():
    rows = [{"category": "computer science", "question_id": i, "options": ["RAM", "CPU"],
             "answer_index": 1, "answer": "B", "question": f"Case {i}?"} for i in range(16)]
    items, report = pilot.select("mmlu_pro", [{"category": "law"}, *rows], "")
    assert report["pool"] == 16
    assert all("\nA. RAM\nB. CPU\n" in item["prompt"] and item["target"] == "B" for item in items)


def test_changed_prompt_or_script_prevents_using_manifest(manifest, tmp_path):
    path = tmp_path / "manifest.json"
    manifest["items"][0]["prompt"] += " Say zero."
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="inputs changed"):
        pilot.read_manifest(path, TABLES)
    manifest.pop("manifest_sha256")
    manifest["protocol"]["script_sha256"] = "0" * 64
    path.write_text(json.dumps({**manifest, "manifest_sha256": pilot.digest(manifest)}), encoding="utf-8")
    with pytest.raises(ValueError, match="Protocol mismatch"):
        pilot.read_manifest(path, TABLES)


@pytest.mark.parametrize(("task", "answer", "expected"), [
    ("gsm8k", "Solution\n#### 1,000", "correct"),
    ("gsm8k", "#### -1000", "wrong"),
    ("gsm8k", "1000", "malformed"),
    ("gsm8k", "#### 1,00,0", "malformed"),
    ("gsm8k", "#### 1000 or 1001", "malformed"),
    ("gsm8k", "#### 999\n#### 1000", "malformed"),
    ("gsm8k", None, "no_visible_answer"),
    ("gsm8k", "<think>\n#### 1000", "no_visible_answer"),
    ("ifeval", "Yes", "correct"),
    ("ifeval", "No, thanks", "wrong"),
    ("ifeval", " ", "no_visible_answer"),
    ("mmlu_pro", "Explanation\nAnswer: B", "correct"),
    ("mmlu_pro", "Answer: A", "wrong"),
    ("mmlu_pro", "Answer: B or A", "malformed"),
])
def test_scores_visible_final_answers_only(manifest, task, answer, expected):
    item = next(row for row in manifest["items"] if row["task"] == task)
    assert pilot.verdict(item, choice(answer), StrictChecker) == expected


def test_truncated_visible_answer_counts_wrong(manifest):
    assert pilot.verdict(manifest["items"][0], choice("#### 1000", "length"), StrictChecker) == "truncated"


@pytest.mark.parametrize(("key", "invalid"), [
    ("id", "other"), ("max_concurrency", 2), ("max_model_len", 2048), ("owned_by", "unknown"),
])
def test_run_rejects_wrong_server_before_sending_prompts(manifest, tmp_path, monkeypatch, key, invalid):
    service = {"id": "muse-bf16", "max_concurrency": 1, "max_model_len": 4096, "owned_by": "hdlab"}
    service[key] = invalid
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(launch("bf16")), encoding="utf-8")
    monkeypatch.setattr(pilot, "request", lambda url, route: {"data": [service]})
    args = SimpleNamespace(launch=path, model="muse-bf16", base_url=URL, hardware="GB10")
    with pytest.raises(ValueError, match="model, context or capacity"):
        pilot.run(args, manifest)


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "prompt", "model", "draft", "tokens", "error"])
def test_compare_rejects_unpaired_or_failed_samples(manifest, change):
    candidate = samples(manifest, "fitq")
    items = candidate["samples"]
    first = items[0]
    if change == "missing":
        items.pop()
    elif change == "extra":
        items.append(first)
    elif change == "duplicate":
        items[1] = first
    elif change == "prompt":
        first["prompt_sha256"] = "f" * 64
    elif change == "model":
        first["response"]["model"] = "other"
    elif change == "draft":
        first["response"]["timings"]["draft_proposed_tokens"] = 1
    elif change == "tokens":
        first["response"]["usage"].update(prompt_tokens=21, total_tokens=28)
    else:
        first["response"]["choices"][0]["finish_reason"] = "error"
    with pytest.raises(ValueError):
        pilot.compare(manifest, samples(manifest, "bf16"), candidate, StrictChecker)


@pytest.mark.parametrize(("field", "value"), [
    ("kv_format", "fp8"), ("drafter", "active"), ("slots", 2), ("context", 8192),
    ("renderer_sha256", "0" * 64), ("template_sha256", "1" * 64), ("lightning_revision", "different"),
    ("base_url", "http://127.0.0.1:8080@other:80"),
])
def test_compare_rejects_different_launch_conditions(manifest, field, value):
    candidate = samples(manifest, "fitq")
    candidate["launch"][field] = value
    with pytest.raises(ValueError):
        pilot.compare(manifest, samples(manifest, "bf16"), candidate, StrictChecker)


def test_compare_rejects_different_generation_limits(manifest):
    candidate = samples(manifest, "fitq")
    candidate["protocol"] = pilot.protocol(4096, TABLES) | {"generation": {"max_tokens": 128}}
    with pytest.raises(ValueError, match="protocol"):
        pilot.compare(manifest, samples(manifest, "bf16"), candidate, StrictChecker)


def test_paired_resampling_keeps_pairs_and_strata_and_marks_undefined_ratios():
    tasks = {
        "same": [(True, True), (False, False)] * 8,
        "gain": [(False, True)] * 16,
        "loss": [(True, False)] * 16,
    }
    scores = pilot.bootstrap(tasks)
    assert scores == pilot.bootstrap(tasks)
    assert scores["same"]["delta_95_pp"] == [0, 0]
    assert scores["gain"]["retention_pct"] is scores["gain"]["retention_95_pct"] is None
    assert scores["mean"]["delta_95_pp"] == [0, 0]
    assert scores["mean"]["retention_95_pct"] == [100, 100]


def test_zero_mean_and_zero_resample_denominators_are_undefined():
    zero = pilot.bootstrap({"zero": [(False, True)] * 16})["mean"]
    assert zero["retention_pct"] is zero["retention_95_pct"] is None
    assert zero["delta_pp"] == 100
    rare = pilot.bootstrap({"rare": [(True, True)] + [(False, True)] * 15})["mean"]
    assert rare["retention_pct"] == 1600
    assert rare["retention_95_pct"] is None
    assert rare["delta_95_pp"][0] < rare["delta_pp"] < rare["delta_95_pp"][1]


def test_cli_runs_both_models_and_writes_only_compact_paired_evidence(manifest, tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "load_checker", lambda: (StrictChecker, TABLES))
    frozen = tmp_path / "manifest.json"
    frozen.write_text(json.dumps(manifest), encoding="utf-8")
    common = ["--manifest", str(frozen)]
    answers = {"Math": "#### 1000", "Reply": "confidential answer", "Computer": "Answer: B"}
    for build in ("bf16", "fitq"):
        model = "muse-" + build
        launch_path = tmp_path / f"{build}-launch.json"
        launch_path.write_text(json.dumps(launch(build)), encoding="utf-8")

        def service(url, route, body=None):
            assert url == URL
            if route == "/v1/models":
                return {"data": [{"id": model, "owned_by": "hdlab", "max_model_len": 4096, "max_concurrency": 1}]}
            assert route == "/v1/chat/completions" and body["model"] == model
            assert body["temperature"] == 0 and body["top_p"] == 1 and body["max_tokens"] == 2048
            assert body["seed"] == 42 and not body["chat_template_kwargs"]["enable_thinking"]
            message, = body["messages"]
            assert message["role"] == "user"
            task = message["content"].split()[0]
            text = "Answer: A" if build == "fitq" and task == "Computer" else answers[task]
            return reply(model, text)

        monkeypatch.setattr(pilot, "request", service)
        assert pilot.main(["run", *common, "--model", model, "--launch", str(launch_path),
                           "--hardware", "GB10", "--base-url", URL, "--output", str(tmp_path / f"{build}.json")]) == 0
    output = tmp_path / "scores.json"
    command = ["compare", *common, "--baseline", str(tmp_path / "bf16.json"),
               "--candidate", str(tmp_path / "fitq.json"), "--output", str(output)]
    assert pilot.main(command) == 0
    report_text = output.read_text(encoding="utf-8")
    assert "confidential answer" not in report_text and "reasoning_content" not in report_text
    report = json.loads(report_text)
    assert len(report["outcomes"]) == 48
    assert report["scores"]["mean"]["retention_pct"] == pytest.approx(200 / 3)
    assert report["scores"]["mean"]["delta_pp"] == pytest.approx(-100 / 3)
    assert report["scores"]["mmlu_pro"]["candidate_pct"] == 0
    assert pilot.main(command) != 0
    assert output.read_text(encoding="utf-8") == report_text
