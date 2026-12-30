from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import sys
from collections import Counter, defaultdict
from contextlib import closing
from importlib.metadata import version
from itertools import groupby, islice
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lm_eval.api.instance import Instance
    from tokenizers import Tokenizer

    from muse_score_runtime import MuseScorer

HARNESS = "0.4.11"
MMLU = {
    "mmlu_abstract_algebra": 100,
    "mmlu_anatomy": 135,
    "mmlu_astronomy": 152,
    "mmlu_business_ethics": 100,
    "mmlu_clinical_knowledge": 265,
    "mmlu_college_biology": 144,
    "mmlu_college_chemistry": 100,
    "mmlu_college_computer_science": 100,
    "mmlu_college_mathematics": 100,
    "mmlu_college_medicine": 173,
    "mmlu_college_physics": 102,
    "mmlu_computer_security": 100,
    "mmlu_conceptual_physics": 235,
    "mmlu_econometrics": 114,
    "mmlu_electrical_engineering": 145,
    "mmlu_elementary_mathematics": 378,
    "mmlu_formal_logic": 126,
    "mmlu_global_facts": 100,
    "mmlu_high_school_biology": 310,
    "mmlu_high_school_chemistry": 203,
    "mmlu_high_school_computer_science": 100,
    "mmlu_high_school_european_history": 165,
    "mmlu_high_school_geography": 198,
    "mmlu_high_school_government_and_politics": 193,
    "mmlu_high_school_macroeconomics": 390,
    "mmlu_high_school_mathematics": 270,
    "mmlu_high_school_microeconomics": 238,
    "mmlu_high_school_physics": 151,
    "mmlu_high_school_psychology": 545,
    "mmlu_high_school_statistics": 216,
    "mmlu_high_school_us_history": 204,
    "mmlu_high_school_world_history": 237,
    "mmlu_human_aging": 223,
    "mmlu_human_sexuality": 131,
    "mmlu_international_law": 121,
    "mmlu_jurisprudence": 108,
    "mmlu_logical_fallacies": 163,
    "mmlu_machine_learning": 112,
    "mmlu_management": 103,
    "mmlu_marketing": 234,
    "mmlu_medical_genetics": 100,
    "mmlu_miscellaneous": 783,
    "mmlu_moral_disputes": 346,
    "mmlu_moral_scenarios": 895,
    "mmlu_nutrition": 306,
    "mmlu_philosophy": 311,
    "mmlu_prehistory": 324,
    "mmlu_professional_accounting": 282,
    "mmlu_professional_law": 1534,
    "mmlu_professional_medicine": 272,
    "mmlu_professional_psychology": 612,
    "mmlu_public_relations": 110,
    "mmlu_security_studies": 245,
    "mmlu_sociology": 201,
    "mmlu_us_foreign_policy": 100,
    "mmlu_virology": 166,
    "mmlu_world_religions": 171,
}
ALGEBRA = "mmlu_abstract_algebra"
ARC = "arc_challenge"
TASKS = {"mmlu": MMLU, ALGEBRA: {ALGEBRA: MMLU[ALGEBRA]}, ARC: {ARC: 1172}}


def score_requests(requests: list[Instance], task: str, tokenizer: Tokenizer,
                   scorer: MuseScorer) -> list[tuple[float, bool]]:
    totals = Counter(request.task_name for request in requests)
    if not totals or not totals.keys() <= TASKS[task].keys():
        raise ValueError(f"Unexpected requests for {task}")
    results = []
    completed = Counter()
    for name, group in groupby(requests, attrgetter("task_name")):
        while batch := list(islice(group, 64)):
            results.extend(_score_batch(batch, tokenizer, scorer))
            completed[name] += len(batch)
            print(f"{name} {completed[name]}/{totals[name]} choices", file=sys.stderr, flush=True)
    if len(results) != len(requests):
        raise ValueError("Incomplete likelihood responses")
    return results


def _score_batch(requests: list[Instance], tokenizer: Tokenizer, scorer: MuseScorer) -> list[tuple[float, bool]]:
    groups = defaultdict(lambda: defaultdict(list))
    for index, request in enumerate(requests):
        if request.request_type != "loglikelihood":
            raise ValueError("Only likelihood requests are supported")
        context, continuation = request.args
        prefix = tokenizer.encode(context.rstrip(), add_special_tokens=False).ids
        whole = tokenizer.encode(context + continuation, add_special_tokens=False).ids
        if not prefix or not continuation or len(whole) <= len(prefix) or whole[:len(prefix)] != prefix:
            raise ValueError("Empty or changed token boundary")
        for position in range(len(prefix), len(whole)):
            groups[tuple(whole[:position])][whole[position]].append(index)

    sums = [0.0] * len(requests)
    greedy = [True] * len(requests)
    for prefix, targets in groups.items():
        scores, best = scorer.score(prefix, list(targets))
        if scores.keys() != targets.keys() or type(best) is not int or best < 0:
            raise ValueError("Invalid target set or greedy ID")
        for target, indices in targets.items():
            value = scores[target]
            if isinstance(value, bool) or not math.isfinite(value) or value > 0:
                raise ValueError("Invalid log probability")
            for index in indices:
                sums[index] += value
                greedy[index] &= target == best
    if not all(map(math.isfinite, sums)):
        raise ValueError("Invalid summed log probability")
    return list(zip(sums, greedy, strict=True))


def aggregate(raw: dict, task: str, limit: int | None) -> dict:
    expected = TASKS[task]
    settings = {"limit": limit, "bootstrap_iters": 100000, "random_seed": 0, "numpy_seed": 1234,
                "torch_seed": 1234, "fewshot_seed": 1234}
    if raw["lm_eval_version"] != HARNESS or any(raw["config"][key] != value for key, value in settings.items()):
        raise ValueError("Incorrect harness version, limit or settings")
    if raw["n-shot"] != dict.fromkeys(expected, 0) or raw["n-samples"].keys() != expected.keys():
        raise ValueError(f"Expected zero-shot results for exactly the requested {task} tasks")
    if raw["samples"].keys() != expected.keys():
        raise ValueError(f"Missing or unexpected samples for {task}")
    counts = {}
    hashes = {}
    for name, original in expected.items():
        effective = min(limit, original) if limit is not None else original
        counts[name] = {"original": original, "effective": effective}
        samples = raw["samples"][name]
        if raw["n-samples"][name] != counts[name] or len(samples) != effective:
            raise ValueError(f"Incorrect number of questions for {name}")
        hashes[name] = _task_hash(name, samples)

    versions = {name: raw["versions"][name] for name in sorted(set(expected) | {task})}
    if any(value != (2 if name == "mmlu" else 1.0) for name, value in versions.items()):
        raise ValueError("Unexpected task version")
    metrics = ["acc", "acc_norm"] if task == ARC else ["acc"]
    results = {}
    for name in versions:
        row = raw["results"][name]
        results[name] = {}
        for metric in metrics:
            key, error = f"{metric},none", f"{metric}_stderr,none"
            results[name][key] = _fraction(row[key])
            results[name][error] = "N/A" if limit == 1 and row[error] == "N/A" else _fraction(row[error])
    return {
        "scope": "probe" if limit is not None or task == ALGEBRA else "full",
        "task": task,
        "lm_eval_version": HARNESS,
        "config": settings,
        "versions": versions,
        "n-shot": raw["n-shot"],
        "n-samples": counts,
        "total": sum(count["effective"] for count in counts.values()),
        "task_hashes": hashes,
        "results": results,
    }


def _task_hash(name: str, samples: list[dict]) -> str:
    digest = hashlib.sha256()
    for index, sample in enumerate(samples):
        choices = len(sample["doc"]["choices"]["text"]) if name == ARC else 4
        if sample["doc_id"] != index or choices < 2 or any(
            len(sample[key]) != choices for key in ("arguments", "resps", "filtered_resps")
        ):
            raise ValueError(f"Incomplete or unordered answers for {name} item {index}")
        for key in ("doc_hash", "prompt_hash", "target_hash"):
            digest.update(sample[key].encode("utf-8"))
    return digest.hexdigest()


def _fraction(value: float) -> float:
    if isinstance(value, bool) or not 0 <= value <= 1:
        raise ValueError("Invalid metric or standard error")
    return float(value)


def evaluate(args: argparse.Namespace) -> dict:
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if version("lm-eval") != HARNESS:
        raise ValueError(f"Expected lm-eval=={HARNESS}")
    source = json.loads(Path(__file__).with_name("muse_source.json").read_text(encoding="utf-8"))["source"]
    path = args.tokenizer / "tokenizer.json"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source["files"]["tokenizer.json"][1]:
        raise ValueError("Expected the pinned Muse tokenizer.json")

    from lm_eval.api.model import LM
    from lm_eval.evaluator import simple_evaluate
    from tokenizers import Tokenizer

    from muse_score_runtime import MuseScorer

    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    class MuseLM(LM):
        def loglikelihood(self, requests):
            return score_requests(requests, args.task, tokenizer, scorer)

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError("Rolling likelihood is unsupported")

        def generate_until(self, requests):
            raise NotImplementedError("Generation is unsupported")

    with closing(MuseScorer(url=args.url, model=args.model, exchange=args.exchange.absolute())) as scorer:
        raw = simple_evaluate(model=MuseLM(), tasks=[args.task], num_fewshot=0, apply_chat_template=False,
                              limit=args.limit, log_samples=True)
    return {
        "model_name": args.model,
        "tokenizer_sha256": digest,
        "tokenizers_version": version("tokenizers"),
        "datasets_version": version("datasets"),
        **aggregate(raw, args.task, args.limit),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Muse multiple-choice continuations on loopback")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local folder with the pinned tokenizer.json")
    parser.add_argument("--url", required=True, help="Lightning scoring endpoint http://127.0.0.1:PORT/v1")
    parser.add_argument("--model", required=True, help="Exact advertised model ID")
    parser.add_argument("--exchange", type=Path, required=True, help="Private directory shared with the scorer")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--limit", type=int, help="Probe questions per subject")
    parser.add_argument("--output", type=Path, required=True, help="Fresh aggregate JSON file")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
            raise ValueError("Choose a fresh output file in an existing directory")
        if args.exchange.is_symlink() or not args.exchange.is_dir():
            raise ValueError("Choose a private exchange directory without a symbolic link")
        result = evaluate(args)
        payload = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as destination:
            print(payload, file=destination)
        print(f"{result['scope']} {args.task} {result['total']} questions -> {args.output}")
        return 0
    except (OSError, ImportError, ValueError, TypeError, LookupError, RuntimeError, http.client.HTTPException) as exc:
        print(f"Scoring failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
