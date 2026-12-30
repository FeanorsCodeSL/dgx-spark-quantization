import json
import sys

import pytest

import muse_probe as probe


LAUNCH = {"model": "muse-test", "context": 65536, "drafter": None}
CALL = {
    "id": "call_19", "type": "function",
    "function": {"name": "lookup_code", "arguments": '{"city":"Madrid"}'},
}


def reply(message: dict, reason: str = "stop", prompt: int = 20) -> dict:
    return {
        "model": "muse-test",
        "choices": [{"index": 0, "finish_reason": reason, "message": {"role": "assistant", **message}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": 2, "total_tokens": prompt + 2},
        "timings": {"ttft_ms": 52, "decode_tok_per_s": 12.5, "draft_accepted_tokens": 0, "draft_proposed_tokens": 0},
    }


def count(text: str) -> int:
    return len(text.split())


def service(endpoint: str, body: dict | None) -> dict:
    if endpoint == "/v1/models":
        return {"data": [{"id": "muse-test", "max_model_len": 65536, "max_concurrency": 1,
                          "owned_by": "hdlab", "capabilities": {"tools": True, "vision": False}}]}
    assert endpoint == "/v1/chat/completions"
    assert body["model"] == "muse-test" and body["max_tokens"] == 256
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    messages = body["messages"]
    text = messages[0]["content"]
    if body.get("tools"):
        assert body["tool_choice"] == "auto"
        if body["stream"]:
            assert body["stream_options"] == {"include_usage": True}
        if "READY" in text:
            return reply({"content": "READY"})
        if len(messages) == 1:
            return reply({"content": None, "tool_calls": [CALL]}, "tool_calls")
        assert messages[1]["tool_calls"] == [CALL]
        assert messages[2]["role"] == "tool" and messages[2]["tool_call_id"] == CALL["id"]
        assert messages[2]["name"] == CALL["function"]["name"]
        return reply({"content": messages[2]["content"]})
    if text.startswith("The secret identifier"):
        marker = text.split()[4].rstrip(".")
        assert text.count(marker) == 1 and text.index(marker) < 100
        return reply({"content": marker}, prompt=count(text))
    return reply({"content": dict(probe.VISIBLE)[text]})


def test_checks_both_tool_round_trips_no_call_and_full_retrieval_ladder():
    result = probe.run_checks(LAUNCH, service, count)
    assert result["ok"] and not result["errors"]
    rows = result["checks"]
    assert {row["check"] for row in rows} >= {
        "tool-ordinary", "replay-ordinary", "tool-stream", "replay-stream", "no-call",
    }
    assert {row["stream"] for row in rows if row["check"].startswith("tool-")} == {False, True}
    assert [row["prompt_tokens"] + 256 for row in rows if "budget" in row] == [2048, 4096, 16384, 32768, 65536]
    assert rows[-1]["decode_tok_per_s"] == 12.5 and rows[-1]["ttft_ms"] == 52
    assert rows[-1]["draft_acceptance"] is None
    assert "QZ7018" not in json.dumps(result)


def test_wrong_advertised_identity_prevents_chat():
    def other_model(endpoint, body):
        assert endpoint == "/v1/models"
        result = service(endpoint, body)
        result["data"][0]["id"] = "different"
        return result

    with pytest.raises(ValueError, match="model ID"):
        probe.run_checks(LAUNCH, other_model, count)


def test_lower_capacity_is_recorded_without_sending_oversize_requests():
    def short_context(endpoint, body):
        response = service(endpoint, body)
        if body is None:
            response["data"][0]["max_model_len"] = 16384
        else:
            assert response["usage"]["prompt_tokens"] + 256 <= 16384
        return response

    result = probe.run_checks(LAUNCH, short_context, count)
    assert not result["ok"] and result["served"]["max_model_len"] == 16384
    assert [row["budget"] for row in result["checks"] if not row["ok"]] == [32768, 65536]


def test_untrusted_probe_endpoint_is_rejected_before_output(tmp_path, monkeypatch, capsys):
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["muse_probe.py", "--launch", "file", "--checkpoint", "path",
                                      "--base-url", "http://192.0.2.1:8080", "--model", "muse-test",
                                      "--output", str(output)])
    assert probe.main() == 1
    assert "127.0.0.1" in capsys.readouterr().err
    assert not output.exists()


def test_stale_launch_path_rejected_before_probing(tmp_path):
    launch = dict(LAUNCH, base_url="http://127.0.0.1:8080", checkpoint=str(tmp_path / "other"))
    with pytest.raises(ValueError, match="checkpoint"):
        probe.check_launch(launch, "muse-test", tmp_path, launch["base_url"])


@pytest.mark.parametrize("arguments", [
    "invalid", "{}", '{"city":"Paris"}', '{"city":"Madrid","extra":3}', '{"city":"Paris","city":"Madrid"}',
])
def test_malformed_tool_arguments_are_not_replayed(arguments):
    call = {**CALL, "function": {**CALL["function"], "arguments": arguments}}
    with pytest.raises(ValueError):
        probe.tool_result({"tool_calls": [call]})


@pytest.mark.parametrize("calls", [
    [], [CALL, CALL], [{**CALL, "id": ""}], [{**CALL, "function": {"name": "wrong"}}],
])
def test_tool_must_have_one_known_function_and_id(calls):
    with pytest.raises(ValueError):
        probe.tool_result({"tool_calls": calls})


@pytest.mark.parametrize(("message", "reason"), [
    ({"content": "4", "tool_calls": [CALL]}, "stop"),
    ({"content": "", "reasoning_content": "4"}, "stop"),
    ({"content": "14"}, "stop"),
    ({"content": "4"}, "length"),
])
def test_hidden_wrong_truncated_or_tool_answer_fails_visible_check(message, reason):
    with pytest.raises(ValueError):
        probe.check_reply({}, reply(message, reason), "muse-test", 65536, "4")


@pytest.mark.parametrize("control", ["replay", "no-call", "retrieval"])
def test_failed_behavior_is_attributed_and_invalidates_run(control):
    def unreliable(endpoint, body):
        result = service(endpoint, body)
        if body:
            messages = body["messages"]
            if control == "replay" and len(messages) > 1:
                return reply({"content": "invented"})
            if control == "no-call" and "READY" in messages[0]["content"]:
                return reply({"tool_calls": [CALL]}, "tool_calls")
            if control == "retrieval" and result["usage"]["prompt_tokens"] == 65536 - 256:
                result["usage"]["prompt_tokens"] -= 1
                result["usage"]["total_tokens"] -= 1
        return result

    result = probe.run_checks(LAUNCH, unreliable, count)
    assert not result["ok"]
    failed = [row for row in result["checks"] if not row["ok"]]
    assert failed and all(row["check"].startswith(control) for row in failed)
    if control == "retrieval":
        assert failed[0]["budget"] == 65536
        assert "truncated" in failed[0]["error"]


def test_missing_usage_or_wrong_reply_identity_cannot_pass():
    response = reply({"content": "4"})
    del response["usage"]
    with pytest.raises(KeyError):
        probe.check_reply({}, response, "muse-test", 65536, "4")
    with pytest.raises(ValueError, match="model"):
        probe.check_reply({}, reply({"content": "4"}), "another", 65536, "4")


def stream_events() -> list[bytes]:
    def event(choices, usage=None):
        data = {"id": "same", "model": "muse-test", "choices": choices, "usage": usage}
        return f"data: {json.dumps(data)}\n\n".encode()

    def chunk(delta, reason=None):
        return event([{"index": 0, "finish_reason": reason, "delta": delta}])

    return [
        chunk({"role": "assistant"}), chunk({"reasoning_content": "private"}),
        chunk({"tool_calls": [{"index": 0, "id": "call_19", "type": "function",
                               "function": {"name": "lookup_code", "arguments": '{"city":'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Madrid"}'}}]}),
        chunk({}, "tool_calls"), event([], reply({})["usage"]), b"data: [DONE]\n\n",
    ]


def test_stream_reassembles_arguments_and_preserves_call_id_for_replay():
    response = probe.parse_stream(stream_events(), "muse-test")
    replay = probe.check_reply({}, response, "muse-test", 65536, None)
    assert replay["result"]["tool_call_id"] == "call_19"
    assert replay["assistant"]["tool_calls"] == [CALL]
    assert replay["assistant"]["reasoning_content"] == "private"


def test_deltas_from_different_responses_cannot_form_one_tool_call():
    events = stream_events()
    events[3] = events[3].replace(b'"same"', b'"different"')
    with pytest.raises(ValueError, match="request"):
        probe.parse_stream(events, "muse-test")


@pytest.mark.parametrize("missing", [-1, -2, -3])
def test_incomplete_stream_is_rejected(missing):
    events = stream_events()
    del events[missing]
    with pytest.raises(ValueError):
        probe.parse_stream(events, "muse-test")


def test_draft_requires_observed_proposals_and_reports_acceptance():
    launch = dict(LAUNCH, drafter="/draft")
    missing = probe.run_checks(launch, service, count)
    assert not missing["ok"] and "no proposals" in missing["errors"][0]

    def draft_service(endpoint, body):
        result = service(endpoint, body)
        if body:
            result["timings"].update(draft_proposed_tokens=4, draft_accepted_tokens=1)
        return result

    result = probe.run_checks(launch, draft_service, count)
    assert result["ok"] and result["checks"][0]["draft_acceptance"] == 0.25


def test_probe_refuses_overwriting_evidence(tmp_path, monkeypatch):
    file = tmp_path / "probe.json"
    file.write_text("first session")
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps(LAUNCH))
    monkeypatch.setattr(sys, "argv", ["muse_probe.py", "--launch", str(launch), "--checkpoint", "path",
                                      "--model", "muse-test", "--output", str(file)])
    assert probe.main() == 1
    assert file.read_text() == "first session"
