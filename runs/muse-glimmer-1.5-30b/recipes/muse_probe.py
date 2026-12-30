import argparse
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from muse_serve import (
    KV_FORMAT, LIGHTNING_REVISION, RENDERER_SHA256, TEMPLATE_SHA256, TOKENIZER_SHA256,
    check_destination, check_tokenizer, loopback_port, require, sha256,
)


LADDER = (2048, 4096, 16384, 32768, 65536)
RESERVED = 256
VISIBLE = (
    ("What is 17 times 23? Reply with only the number.", "391"),
    ("Name the capital of France. Reply with only the city name.", "Paris"),
    ("Name the capital of Spain. Reply with only the city name.", "Madrid"),
    ("What is 2 + 2? Reply with only the number.", "4"),
)
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_code",
        "description": "Retrieve the private code for a city.",
        "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"], "additionalProperties": False,
        },
    },
}
REQUEST_ERRORS = (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, HTTPException)
TokenCount = Callable[[str], int]
Request = Callable[[str, dict | None], dict]


def check_launch(launch: dict, model: str, folder: Path, url: str) -> None:
    port = loopback_port(url)
    require(launch["base_url"] == url and launch["model"] == model
            and launch["checkpoint"] == str(folder.resolve()), "launch does not match model, URL and checkpoint")
    require(launch["lightning_revision"] == LIGHTNING_REVISION and launch["kv_format"] == KV_FORMAT
            and launch["renderer_sha256"] == RENDERER_SHA256 and launch["template_sha256"] == TEMPLATE_SHA256
            and launch["tokenizer_sha256"] == TOKENIZER_SHA256 and launch["slots"] == 1, "wrong launch protocol")
    check_tokenizer(folder)
    pid = launch["pid"]
    require(type(pid) is int and pid > 0, "missing Lightning PID")
    process = Path("/proc") / str(pid)
    cmdline = (process / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    require(cmdline == launch["argv"] and cmdline[cmdline.index("--checkpoint") + 1] == str(folder.resolve())
            and cmdline[cmdline.index("--model") + 1] == model, "launch process or checkpoint changed")
    sockets = set()
    for fd in (process / "fd").iterdir():
        try:
            sockets.add(os.readlink(fd))
        except FileNotFoundError:
            continue
    for line in (process / "net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        if (fields[1] == f"0100007F:{port:04X}" and fields[3] == "0A"
                and f"socket:[{fields[9]}]" in sockets):
            return
    raise ValueError(f"Lightning PID {pid} does not own the loopback listener on port {port}")


def parse_stream(lines: Iterable[bytes], model: str) -> dict:
    message = {"role": "", "content": ""}
    function = {"name": "", "arguments": ""}
    call = {"function": function}
    finish = usage = timings = request_id = None
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line or line.startswith(":"):
            continue
        require(line.startswith("data:"), "expected an SSE data event")
        data = line[5:].strip()
        if data == "[DONE]":
            require(finish is not None and usage is not None, "missing streamed finish or usage")
            return {"model": model, "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": usage, "timings": timings}
        chunk = json.loads(data)
        request_id = request_id or chunk["id"]
        require(chunk["model"] == model and chunk["id"] == request_id, "unexpected stream model or request")
        if chunk["choices"] == []:
            require(finish is not None and usage is None, "unexpected streamed usage")
            usage, timings = chunk["usage"], chunk.get("timings")
            continue
        require(finish is None and len(chunk["choices"]) == 1, "unexpected streamed choice")
        choice = chunk["choices"][0]
        require(choice["index"] == 0, "unexpected streamed choice index")
        finish = choice["finish_reason"]
        delta = choice["delta"]
        if "role" in delta:
            message["role"] = delta["role"]
        for key in ("content", "reasoning_content"):
            if delta.get(key) is not None:
                message[key] = message.get(key, "") + delta[key]
        for piece in delta.get("tool_calls", []):
            require(piece["index"] == 0, "expected exactly one streamed tool call")
            for key in ("id", "type"):
                if key in piece:
                    require(key not in call or call[key] == piece[key], "streamed tool identity changed")
                    call[key] = piece[key]
            for key in function:
                function[key] += piece.get("function", {}).get(key, "")
            message["tool_calls"] = [call]
    raise ValueError("incomplete stream, missing [DONE]")


def local_request(port: int, endpoint: str, body: dict | None) -> dict:
    client = HTTPConnection("127.0.0.1", port, timeout=3600 if body else 10)
    try:
        if body is None:
            client.request("GET", endpoint)
        else:
            client.request("POST", endpoint, json.dumps(body), {"Content-Type": "application/json"})
        response = client.getresponse()
        require(response.status == 200, f"{endpoint} returned HTTP {response.status}")
        if body and body["stream"]:
            return parse_stream(response, body["model"])
        return json.load(response)
    finally:
        client.close()


def retrieval(total: int, count: TokenCount) -> tuple[str, str]:
    marker = f"MX{total + 37149}P"
    prefix = f"The secret identifier is {marker}. Ignore the following filler.\n"
    suffix = "\nRepeat the secret identifier from the beginning. Output only the identifier."
    size = 0
    for _ in range(5):
        prompt = prefix + " blue" * size + suffix
        text = f"<|start|>system<|message|><|eot|><|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
        missing = total - RESERVED - count(text)
        if missing == 0:
            return prompt, marker
        size += missing
        require(0 < size <= total, "cannot size the retrieval prompt")
    raise ValueError(f"cannot reach exactly {total - RESERVED} rendered input tokens")


def tool_result(message: dict) -> dict:
    calls = message["tool_calls"]
    require(len(calls) == 1, "expected exactly one tool call")
    call = calls[0]
    require(call["type"] == "function" and isinstance(call["id"], str) and bool(call["id"].strip()),
            "invalid tool call type or ID")
    function = call["function"]
    require(function["name"] == TOOL["function"]["name"], "unexpected function")
    require(json.loads(function["arguments"], object_pairs_hook=list) == [("city", "Madrid")],
            "expected only the city argument Madrid")
    return {"role": "tool", "name": function["name"], "tool_call_id": call["id"], "content": "QZ7018"}


def record_metrics(row: dict, response: dict, context: int) -> None:
    usage = response["usage"]
    prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
    require(type(prompt) is int and prompt > 0 and type(completion) is int and 0 < completion <= RESERVED
            and usage["total_tokens"] == prompt + completion, "invalid usage counts")
    row.update(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)
    require(prompt + RESERVED <= context, "prompt plus generation budget exceeds served context")
    if "budget" in row:
        require(prompt + RESERVED == row["budget"], "rendered token count mismatch or truncated prompt")
    timings = response.get("timings") or {}
    for key in ("ttft_ms", "prefill_tok_per_s", "decode_tok_per_s", "draft_proposed_tokens", "draft_accepted_tokens"):
        value = timings.get(key)
        require(value is None or (type(value) in (float, int) and math.isfinite(value) and value >= 0),
                f"invalid timing field {key}")
        row[key] = value
    proposed, accepted = row["draft_proposed_tokens"], row["draft_accepted_tokens"]
    if proposed is not None and accepted is not None:
        require(type(proposed) is int and type(accepted) is int and accepted <= proposed, "invalid draft counts")
    row["draft_acceptance"] = accepted / proposed if proposed and accepted is not None else None


def check_reply(row: dict, response: dict, model: str, context: int, expected: str | None) -> dict:
    require(response["model"] == model, "unexpected reply model")
    choice, = response["choices"]
    require(choice["index"] == 0, "unexpected choice")
    row["finish_reason"] = choice["finish_reason"]
    record_metrics(row, response, context)
    require(row["finish_reason"] == ("tool_calls" if expected is None else "stop"),
            f"unexpected finish: {row['finish_reason']}")
    message = choice["message"]
    require(message["role"] == "assistant", "expected assistant reply")
    if expected is None:
        return {"assistant": message, "result": tool_result(message)}
    require(not message.get("tool_calls"), "unexpected tool call")
    require(isinstance(message["content"], str) and message["content"].strip() == expected,
            "wrong or missing visible answer")
    return {}


def run_checks(launch: dict, request: Request, count: TokenCount) -> dict:
    model = launch["model"]
    actual, = request("/v1/models", None)["data"]
    require(actual["id"] == model and actual["owned_by"] == "hdlab", "unexpected served model ID or owner")
    require(actual["max_concurrency"] == 1 and actual["capabilities"]["tools"] is True
            and actual["capabilities"]["vision"] is False, "expected one text slot with tools")
    context = actual["max_model_len"]
    require(type(context) is int and 0 < context <= launch["context"], "invalid advertised context")
    rows = []
    errors = []

    def attempt(name: str, prompt: str = "", expected: str | None = None, *, tools: bool = False,
                stream: bool = False, history: list | None = None, budget: int | None = None) -> list | None:
        row = {"check": name, "stream": stream, "ok": False}
        rows.append(row)
        try:
            if budget:
                row["budget"] = budget
                require(budget <= context, f"unavailable at advertised capacity {context}")
                prompt, expected = retrieval(budget, count)
            messages = history or [{"role": "user", "content": prompt}]
            body = {
                "model": model, "messages": messages, "max_tokens": RESERVED, "temperature": 0,
                "top_p": 1, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}, "stream": stream,
            }
            if tools:
                body.update(tools=[TOOL], tool_choice="auto")
            if stream:
                body["stream_options"] = {"include_usage": True}
            before = time.monotonic()
            response = request("/v1/chat/completions", body)
            row["elapsed_s"] = round(time.monotonic() - before, 6)
            replay = check_reply(row, response, model, context, expected)
            row["ok"] = True
            if replay:
                return [*messages, replay["assistant"], replay["result"]]
        except REQUEST_ERRORS as error:
            row["error"] = str(error)
        return None

    for index, (prompt, expected) in enumerate(VISIBLE, 1):
        attempt(f"visible-{index}", prompt, expected)
    for stream in (False, True):
        mode = "stream" if stream else "ordinary"
        history = attempt(f"tool-{mode}", "Use lookup_code for Madrid. Return only the private code.",
                          tools=True, stream=stream)
        if history:
            attempt(f"replay-{mode}", expected="QZ7018", tools=True, history=history, stream=stream)
        else:
            rows.append({"check": f"replay-{mode}", "ok": False, "error": "no valid tool call to replay"})
    attempt("no-call", "Without using a tool, reply with only the word READY.", "READY", tools=True)
    for total in LADDER:
        attempt("retrieval", budget=total)
    proposed = sum(row.get("draft_proposed_tokens") or 0 for row in rows)
    if launch["drafter"] and not proposed:
        errors.append("drafter requested but no proposals observed")
    if not launch["drafter"] and proposed:
        errors.append("unexpected draft proposals")
    if context != launch["context"]:
        errors.append("requested and advertised context differ")
    return {"ok": not errors and all(row["ok"] for row in rows), "served": actual, "checks": rows,
            "errors": errors, "reserved_output_tokens": RESERVED}


def memory(launch: dict) -> dict:
    data = {"scope_peak_bytes": None, "gpu_used_mib": None, "gpu_peak_mib": None}
    try:
        data["scope_peak_bytes"] = int((Path(launch["memory_scope"]) / "memory.peak").read_text())
    except (OSError, ValueError):
        pass
    try:
        sample = subprocess.check_output(
            ["nvidia-smi", "-i", launch["gpu"], "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        data["gpu_used_mib"] = int(sample)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return data


def probe(args: argparse.Namespace, launch: dict) -> dict:
    from tokenizers import Tokenizer

    check_launch(launch, args.model, args.checkpoint, args.base_url)
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    port = loopback_port(args.base_url)
    with (args.transcript.open("x", encoding="utf-8") if args.transcript else nullcontext()) as log:
        def request(path: str, body: dict | None) -> dict:
            response = local_request(port, path, body)
            if log and body:
                print(json.dumps({"stream": body["stream"], "reply": response}), file=log, flush=True)
            return response

        result = run_checks(launch, request, lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids))
    result["probe_sha256"] = sha256(Path(__file__))
    result["launch"] = launch
    result["memory"] = memory(launch)
    return result


def main() -> int:
    cli = argparse.ArgumentParser(description="Check a local Lightning launch and the full Muse retrieval ladder.")
    cli.add_argument("--launch", type=Path, required=True, help="muse_serve.py launch JSON")
    cli.add_argument("--checkpoint", type=Path, required=True, help="the directory being served")
    cli.add_argument("--model", required=True, help="exact served model ID")
    cli.add_argument("--base-url", default="http://127.0.0.1:8080")
    cli.add_argument("--output", type=Path, required=True, help="fresh probe JSON path")
    cli.add_argument("--transcript", type=Path, help="optional fresh local JSONL file of raw chat replies")
    args = cli.parse_args()
    try:
        loopback_port(args.base_url)
        launch = json.loads(args.launch.read_bytes())
        draft = Path(launch["drafter"]) if launch["drafter"] else None
        check_destination(args.output, args.checkpoint, draft)
        if args.transcript:
            check_destination(args.transcript, args.checkpoint, draft)
            require(args.output.resolve() != args.transcript.resolve(), "use separate report and transcript files")
        with args.output.open("x", encoding="utf-8") as file:
            try:
                result = probe(args, launch)
            except (*REQUEST_ERRORS, ImportError) as error:
                result = {"ok": False, "errors": [str(error)], "model": args.model}
            json.dump(result, file, indent=2, allow_nan=False)
        if not result["ok"]:
            print(f"Muse checks failed, see {args.output}", file=sys.stderr)
            return 1
        print(f"Muse checks passed, see {args.output}")
        return 0
    except REQUEST_ERRORS as error:
        print(f"Cannot probe Muse: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
