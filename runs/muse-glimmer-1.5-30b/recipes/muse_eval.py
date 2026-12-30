import argparse
import gzip
import hashlib
import http.client
import json
import math
import random
import re
import statistics
import sys
import unicodedata
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

COUNT = 16
SEED = 42
RESAMPLES = 10_000
PUNKT_SHA256 = "21203caa096f1bcfffb653eb052b3b6a32461d9c8b80eaa674a9a8099400e1ac"
DATASETS = {
    "gsm8k": {
        "file": "gsm8k.parquet",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "sha256": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    },
    "ifeval": {
        "file": "ifeval.jsonl",
        "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "sha256": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
    },
    "mmlu_pro": {
        "file": "mmlu_pro.parquet",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "sha256": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    },
}
CORPORA = {
    "default_calib.jsonl.gz": "02446ae1fe642538d74cb8423e8acf1ecbb37d4b2e529adbdc58749c52f4602b",
    "default_eval.jsonl.gz": "94ca21fde1c725f70f8a15926141cb72fb5f37093a81aed92044668a7ca46022",
}
IFEVAL = {
    "evaluation_lib": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
}
PACKAGES = {
    "pyarrow": "21.0.0",
    "absl-py": "2.3.1",
    "langdetect": "1.0.9",
    "nltk": "3.9.2",
    "immutabledict": "4.2.1",
}
ENGINE = {
    "lightning_revision": "462ced3b446cc386b26f880643f13de838701a8a",
    "renderer_sha256": "ae5bf524bf717b0c3a16d3f9e7d57be3aaea39fd983694f2b76ba8d205e8d0ab",
    "template_sha256": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
    "tokenizer_sha256": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "kv_format": "rht_int8_kv",
    "slots": 1,
    "drafter": None,
}
GENERATION = {
    "seed": SEED,
    "max_tokens": 2048,
    "temperature": 0,
    "top_p": 1,
    "min_p": 0,
    "top_k": 1,
    "repetition_penalty": 1,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
NUMBER = re.compile(r"#### (-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)\.?")


def require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def verify_file(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    require(actual == expected, f"SHA-256 mismatch for {path}")


def load_checker() -> tuple[ModuleType, str]:
    for name, pin in PACKAGES.items():
        require(version(name) == pin, f"Expected {name}=={pin}")

    import nltk
    from instruction_following_eval import evaluation_lib, instructions, instructions_registry, instructions_util
    from langdetect import DetectorFactory

    for module in (evaluation_lib, instructions, instructions_registry, instructions_util):
        path = Path(module.__file__)
        verify_file(path, IFEVAL[path.stem])
    DetectorFactory.seed = SEED
    english = Path(str(nltk.data.find("tokenizers/punkt_tab/english/")))
    tables = ["abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt"]
    table_hash = digest([hashlib.sha256((english / name).read_bytes()).hexdigest() for name in tables])
    require(table_hash == PUNKT_SHA256, "Unexpected English punkt_tab files under NLTK_DATA")
    example = {"key": 0, "prompt": "Avoid commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    require(strict(evaluation_lib, example, "yes") and not strict(evaluation_lib, example, "no, thanks"),
            "IFEval strict smoke check failed")
    return evaluation_lib, table_hash


def strict(checker: ModuleType, example: dict, answer: str) -> bool:
    item = checker.InputExample(**example)
    result = checker.test_instruction_following_strict(item, {item.prompt: answer})
    return result.follow_all_instructions


def protocol(context: int, tables: str) -> dict:
    require(type(context) is int and context > GENERATION["max_tokens"], "Context must leave room for prompts")
    return {
        "engine": {**ENGINE, "context": context},
        "generation": GENERATION,
        "examples": 0,
        "items_per_task": COUNT,
        "datasets": DATASETS,
        "corpora": CORPORA,
        "ifeval_revision": "e6890f85757dd84e27ca6df2dd30651dafad28e0",
        "packages": PACKAGES,
        "punkt_tab_english_sha256": tables,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "resamples": RESAMPLES,
        "seed": SEED,
    }


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def corpus_text(fitq: Path) -> tuple[str, dict]:
    messages = []
    counts = {}
    for name, sha in CORPORA.items():
        path = fitq / "fitq" / "text" / name
        verify_file(path, sha)
        counts[name] = 0
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                if "text" in record:
                    messages.append(normalize(record["text"]))
                else:
                    messages.extend(normalize(m["content"]) for m in record["messages"])
                counts[name] += 1
    return "\n".join(messages), counts


def read_dataset(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def number(text: str) -> str | None:
    if text.count("####") != 1:
        return None
    match = NUMBER.fullmatch(text.strip().splitlines()[-1].strip())
    return match.group(1).replace(",", "") if match else None


def select(task: str, rows: list[dict], corpus: str) -> tuple[list[dict], dict]:
    key = {"gsm8k": None, "ifeval": "key", "mmlu_pro": "question_id"}[task]
    pool = {}
    for index, row in enumerate(rows):
        if task == "mmlu_pro" and row["category"] != "computer science":
            continue
        item_id = f"{task}/{row[key] if key else index}"
        require(item_id not in pool, f"Duplicate ID {item_id}")
        pool[item_id] = row
    seen = set()
    items = []
    skipped = {"overlap": 0, "duplicate": 0}
    for item_id in sorted(pool, key=lambda uid: digest([SEED, uid])):
        row = pool[item_id]
        question = row["prompt" if task == "ifeval" else "question"]
        normalized = normalize(question)
        require(bool(normalized), f"Empty question {item_id}")
        if normalized in corpus:
            skipped["overlap"] += 1
            continue
        if normalized in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(normalized)
        if task == "gsm8k":
            prompt = question + "\nShow your work. End with a line containing #### followed by a space and the number."
            target = number(row["answer"])
            require(target is not None, f"Invalid GSM8K target {item_id}")
        elif task == "ifeval":
            prompt = question
            target = {k: row[k] for k in ("key", "instruction_id_list", "kwargs")}
            require(len(target["instruction_id_list"]) == len(target["kwargs"]) > 0, f"Invalid instructions {item_id}")
        else:
            options = row["options"]
            letters = "ABCDEFGHIJ"[:len(options)]
            require(2 <= len(options) <= 10 and 0 <= row["answer_index"] < len(letters)
                    and row["answer"] == letters[row["answer_index"]],
                    f"Invalid options {item_id}")
            choices = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, options))
            prompt = f"{question}\n{choices}\nEnd with a line containing Answer: followed by a space and one option letter."
            target = row["answer"]
        items.append({"id": item_id, "task": task, "prompt": prompt, "target": target})
        if len(items) == COUNT:
            return items, {"pool": len(pool), "skipped": skipped}
    raise ValueError(f"Fewer than {COUNT} eligible {task} items")


def freeze(args: argparse.Namespace, tables: str) -> dict:
    verify_file(args.template, ENGINE["template_sha256"])
    corpus, counts = corpus_text(args.fitq)
    manifest = {"protocol": protocol(args.context, tables), "screening": {"records": counts}, "items": []}
    for task, source in DATASETS.items():
        path = args.data / source["file"]
        verify_file(path, source["sha256"])
        items, report = select(task, read_dataset(path), corpus)
        manifest["screening"][task] = report
        manifest["items"].extend(items)
    return {**manifest, "manifest_sha256": digest(manifest)}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_manifest(path: Path, tables: str) -> dict:
    manifest = read_json(path)
    expected = manifest.pop("manifest_sha256")
    require(expected == digest(manifest), "Frozen inputs changed")
    settings = manifest["protocol"]
    require(digest(settings) == digest(protocol(settings["engine"]["context"], tables)), "Protocol mismatch")
    items = manifest["items"]
    require(Counter(item["task"] for item in items) == {task: COUNT for task in DATASETS}, "Incomplete suite")
    require(len({item["id"] for item in items}) == len(items), "Duplicate frozen ID")
    return {**manifest, "manifest_sha256": expected}


def validate_launch(launch: dict, model: str, url: str, engine: dict) -> None:
    require(bool(model.strip()) and launch["model"] == model, "Launch model mismatch")
    require(url == launch["base_url"] and bool(re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", url)),
            "Use the launch loopback URL http://127.0.0.1:PORT")
    require(0 < int(url.rsplit(":", 1)[1]) <= 65535, "Invalid port")
    require(launch["format"] in ("bf16", "fitq"), "Expected bf16 or fitq launch")
    require(bool(re.fullmatch("[0-9a-f]{64}", launch["weights_sha256"])), "Expected a SHA-256 weight digest")
    require(type(launch["host_embed"]) is bool and "max_vram" in launch, "Missing launch placement or cap")
    require(digest({key: launch[key] for key in engine}) == digest(engine), "Launch differs from frozen engine")


def request(url: str, route: str, body: dict | None = None) -> dict:
    connection = http.client.HTTPConnection(url.removeprefix("http://"), timeout=600)
    try:
        data = json.dumps(body).encode() if body else None
        connection.request("POST" if body else "GET", route, data, {"Content-Type": "application/json"})
        response = connection.getresponse()
        require(response.status == 200, f"{route} returned HTTP {response.status}")
        return json.load(response)
    finally:
        connection.close()


def validate_reply(reply: dict, model: str, context: int) -> None:
    require(reply["model"] == model, "Completion model mismatch")
    choice, = reply["choices"]
    require(choice["message"]["role"] == "assistant", "Invalid assistant message")
    require(choice["finish_reason"] in ("stop", "length", "tool_calls"), "Failed generation")
    timing = reply["timings"]
    require(timing["draft_proposed_tokens"] == timing["draft_accepted_tokens"] == 0, "Draft activity detected")
    speed = timing["decode_tok_per_s"]
    require(math.isfinite(speed) and speed >= 0, "Invalid decode rate")
    usage = reply["usage"]
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    limit = GENERATION["max_tokens"]
    require(type(prompt) is int and type(output) is int and 0 < prompt <= context - limit
            and 0 <= output <= limit and usage["total_tokens"] == prompt + output, "Invalid usage")


def identity(item: dict) -> dict:
    return {"task": item["task"], "id": item["id"], "prompt_sha256": digest(item["prompt"])}


def run(args: argparse.Namespace, manifest: dict) -> dict:
    engine = manifest["protocol"]["engine"]
    launch = read_json(args.launch)
    validate_launch(launch, args.model, args.base_url, engine)
    require(bool(args.hardware.strip()), "Name the measured hardware")
    served = request(args.base_url, "/v1/models")["data"]
    require(len(served) == 1 and served[0]["id"] == args.model and served[0]["owned_by"] == "hdlab"
            and served[0]["max_model_len"] == engine["context"] and served[0]["max_concurrency"] == 1,
            "Lightning model, context or capacity mismatch")
    samples = []
    for item in manifest["items"]:
        body = {**GENERATION, "model": args.model, "messages": [{"role": "user", "content": item["prompt"]}]}
        reply = request(args.base_url, "/v1/chat/completions", body)
        validate_reply(reply, args.model, engine["context"])
        samples.append({**identity(item), "response": reply})
        print(f"{len(samples)}/{len(manifest['items'])} {item['id']}", flush=True)
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "protocol": manifest["protocol"],
        "launch": launch,
        "hardware": args.hardware,
        "samples": samples,
    }


def verdict(item: dict, choice: dict, checker: ModuleType) -> str:
    if choice["finish_reason"] == "length":
        return "truncated"
    message = choice["message"]
    answer = message.get("content")
    if choice["finish_reason"] == "tool_calls" or message.get("tool_calls"):
        return "malformed"
    if not isinstance(answer, str) or not answer.strip() or re.search(r"</?think>|to=self<\|message\|>", answer):
        return "no_visible_answer"
    if item["task"] == "ifeval":
        random.seed(SEED)
        correct = strict(checker, {"prompt": item["prompt"], **item["target"]}, answer)
    else:
        if item["task"] == "gsm8k":
            parsed = number(answer)
        else:
            match = re.fullmatch(r"Answer: ([A-J])", answer.strip().splitlines()[-1].strip())
            parsed = match.group(1) if match and answer.count("Answer:") == 1 else None
        if parsed is None:
            return "malformed"
        correct = parsed == item["target"]
    return "correct" if correct else "wrong"


def validate_run(raw: dict, manifest: dict, build: str) -> dict:
    require(raw["manifest_sha256"] == manifest["manifest_sha256"]
            and digest(raw["protocol"]) == digest(manifest["protocol"]), f"Mismatched {build} protocol")
    launch = raw["launch"]
    engine = manifest["protocol"]["engine"]
    validate_launch(launch, launch["model"], launch["base_url"], engine)
    require(launch["format"] == build, f"Expected {build} results")
    require(bool(raw["hardware"].strip()), f"Missing {build} hardware")
    require(len(raw["samples"]) == len(manifest["items"]), f"Incomplete or extra {build} samples")
    counts = Counter()
    speeds = []
    for sample, item in zip(raw["samples"], manifest["items"], strict=True):
        expected = identity(item)
        require({key: sample[key] for key in expected} == expected, f"Mismatched {build} sample {item['id']}")
        reply = sample["response"]
        validate_reply(reply, launch["model"], engine["context"])
        counts.update({key: reply["usage"][key] for key in ("prompt_tokens", "completion_tokens")})
        speeds.append(reply["timings"]["decode_tok_per_s"])
    return {
        **{key: launch[key] for key in ("model", "format", "weights_sha256", "host_embed", "max_vram")},
        "hardware": raw["hardware"],
        "raw_sha256": digest(raw),
        "median_decode_tok_per_s": statistics.median(speeds),
        **counts,
    }


def interval(values: list[float]) -> list[float]:
    quantiles = statistics.quantiles(values, n=40, method="inclusive")
    return [quantiles[0], quantiles[-1]]


def summarize(pairs: list[tuple[bool, bool]], draws: list[tuple[int, int]]) -> dict:
    n = len(pairs)
    baseline = sum(left for left, _ in pairs)
    candidate = sum(right for _, right in pairs)
    return {
        "n": n,
        "baseline_pct": baseline * 100 / n,
        "candidate_pct": candidate * 100 / n,
        "delta_pp": (candidate - baseline) * 100 / n,
        "delta_95_pp": interval([(b - a) * 100 / n for a, b in draws]),
        "retention_pct": candidate * 100 / baseline if baseline else None,
        "retention_95_pct": interval([b * 100 / a for a, b in draws]) if all(a for a, _ in draws) else None,
    }


def bootstrap(tasks: dict[str, list[tuple[bool, bool]]]) -> dict:
    rng = random.Random(SEED)
    scores = {}
    totals = [(0, 0)] * RESAMPLES
    for task, pairs in tasks.items():
        require(len(pairs) == COUNT, f"Incomplete task {task}")
        draws = []
        for i, (baseline, candidate) in enumerate(totals):
            left, right = zip(*rng.choices(pairs, k=COUNT))
            a, b = sum(left), sum(right)
            draws.append((a, b))
            totals[i] = baseline + a, candidate + b
        scores[task] = summarize(pairs, draws)
    scores["mean"] = summarize([pair for pairs in tasks.values() for pair in pairs], totals)
    return scores


def compare(manifest: dict, baseline: dict, candidate: dict, checker: ModuleType) -> dict:
    left = validate_run(baseline, manifest, "bf16")
    right = validate_run(candidate, manifest, "fitq")
    require(left["weights_sha256"] != right["weights_sha256"], "Identical build digests")
    outcomes = []
    tasks = {task: [] for task in DATASETS}
    for item, a, b in zip(manifest["items"], baseline["samples"], candidate["samples"], strict=True):
        replies = [a["response"], b["response"]]
        require(replies[0]["usage"]["prompt_tokens"] == replies[1]["usage"]["prompt_tokens"],
                f"Different prompt token counts for {item['id']}")
        before, after = [verdict(item, reply["choices"][0], checker) for reply in replies]
        outcomes.append({**identity(item), "baseline": before, "candidate": after})
        tasks[item["task"]].append((before == "correct", after == "correct"))
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "protocol": manifest["protocol"],
        "screening": manifest["screening"],
        "baseline": left,
        "candidate": right,
        "scores": bootstrap(tasks),
        "outcomes": outcomes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Matched Muse pilot using generated chat answers")
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("freeze", help="Verify local inputs and select 16 items per task")
    prepare.add_argument("--data", type=Path, required=True, help="Local directory with pinned dataset files")
    prepare.add_argument("--fitq", type=Path, required=True, help="FITQ source root containing fitq/text")
    prepare.add_argument("--template", type=Path, required=True, help="Muse chat_template.jinja")
    prepare.add_argument("--context", type=int, default=65536, help="Total tokens for both launches")
    generate = actions.add_parser("run", help="Collect local raw replies from one no-draft launch")
    generate.add_argument("--base-url", required=True, help="http://127.0.0.1:PORT")
    generate.add_argument("--model", required=True, help="Exact advertised model ID")
    generate.add_argument("--launch", type=Path, required=True, help="muse_serve launch JSON")
    generate.add_argument("--hardware", required=True, help="Measured GPU and host type")
    score = actions.add_parser("compare", help="Validate and score both complete runs")
    score.add_argument("--baseline", type=Path, required=True, help="BF16 raw JSON")
    score.add_argument("--candidate", type=Path, required=True, help="FITQ raw JSON")
    for action in (generate, score):
        action.add_argument("--manifest", type=Path, required=True, help="Frozen local JSON")
    for action in (prepare, generate, score):
        action.add_argument("--output", required=True, type=Path, help="Fresh JSON file in an existing directory")
    args = parser.parse_args(argv)
    try:
        require(not args.output.exists() and not args.output.is_symlink() and args.output.parent.is_dir(),
                f"Choose a fresh file in an existing directory: {args.output}")
        checker, tables = load_checker()
        if args.action == "freeze":
            result = freeze(args, tables)
        else:
            manifest = read_manifest(args.manifest, tables)
            if args.action == "run":
                result = run(args, manifest)
            else:
                result = compare(manifest, read_json(args.baseline), read_json(args.candidate), checker)
        payload = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as destination:
            print(payload, file=destination)
        print(f"{args.output} manifest_sha256={result['manifest_sha256']}")
        return 0
    except (OSError, ValueError, TypeError, LookupError, AttributeError, ImportError, http.client.HTTPException) as exc:
        print(f"{args.action} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
