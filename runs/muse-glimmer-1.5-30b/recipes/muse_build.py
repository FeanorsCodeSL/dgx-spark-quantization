import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from muse_parity import PINS, check_files, check_guard, inputs, read_json, require_parity, runtime_root

PRODUCTS = {
    "plan": ("plan.json",),
    "dry-run": ("dry-run.json",),
    "convert": ("raw", "raw.verify.json"),
    "heal": ("healed", "healed.verify.json", "heal.json"),
    "select": ("raw.eval.json", "healed.eval.json", "comparison.json", "selection.json"),
    "draft": ("draft", "draft.verify.json", "pair.json"),
}
SCRATCH = {"convert": ("raw.work",), "heal": ("heal.work",)}
DIGEST = re.compile("[0-9a-f]{64}")
MIN_FREE = 675_500_000_000


def save(path: Path, document: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints(out: Path, phase: str) -> dict:
    result = {}
    for name in PRODUCTS[phase]:
        target = out / name
        if target.is_symlink() or not target.exists():
            raise ValueError(f"Missing or redirected output {target}")
        for path in target.rglob("*") if target.is_dir() else [target]:
            if path.is_symlink():
                raise ValueError(f"Redirected output {path}")
            if path.is_file():
                result[path.relative_to(out).as_posix()] = sha256(path)
    return result


def require_fresh(out: Path, phase: str) -> None:
    if phase == "heal" and any(out.glob(".healed.fitq_heal_*.partial")):
        raise FileExistsError("Refusing occupied healing staging path")
    for name in PRODUCTS[phase] + SCRATCH.get(phase, ()):
        path = out / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing occupied {phase} path {path}")


def require_space(free: int, scratch_gb: float) -> None:
    needed = max(MIN_FREE, math.ceil((scratch_gb + 100) * 1e9))
    if free < needed:
        raise ValueError(f"Need {needed:,} free bytes on local NVMe, found {free:,}")


def require_verified(receipt: dict, folder: Path, drafter: bool = False) -> None:
    manifest = folder.resolve() / "fitq_manifest.json"
    if (receipt["ok"] is not True or receipt["errors"] != [] or receipt["is_drafter"] is not drafter
            or receipt["snapshot"] != "2.0" or Path(receipt["folder"]).resolve() != folder.resolve()
            or Path(receipt["path"]).resolve() != manifest or receipt["file_sha256"] != sha256(manifest)
            or not DIGEST.fullmatch(receipt["weights_sha256"])):
        raise ValueError(f"{folder}: failed FITQ verification or wrong build identity")
    for field in ("payloads_verified", "tensors_total", "scales_verified", "sample_decode_checked"):
        if type(receipt[field]) is not int or receipt[field] <= 0:
            raise ValueError(f"{folder}: missing positive {field}, check reader2 and checkpoint")
    if receipt["payloads_verified"] != receipt["tensors_total"]:
        raise ValueError(f"{folder}: incomplete payload verification")
    header = read_json(manifest)
    meta = header["meta"]
    if (meta.get("partial") is not None or meta.get("trim") is not None
            or meta["weights_sha256"] != receipt["weights_sha256"]
            or len(header["tensors"]) != receipt["tensors_total"]):
        raise ValueError(f"{folder}: partial checkpoint or inconsistent weight digest")
    checks = receipt["folder_checks"]
    if drafter:
        if checks != {} or not receipt["codes"].get("fq4") or meta["drafter"]["linear"] != "fq4":
            raise ValueError(f"{folder}: expected standalone FQ4 drafter")
    elif (meta["model"]["model_type"] != "muse_glimmer" or meta["model"]["layers"] != 52
          or any(t.get("role") == "vision" for t in header["tensors"].values())
          or checks.get("config.json") != "ok"
          or not re.fullmatch(r"ok \(.+\)", checks.get("tokenizer", ""))
          or not re.fullmatch(r"verified \([1-9]\d* files\)", checks.get("source_files", ""))):
        raise ValueError(f"{folder}: incomplete folder checks")


def require_healed(report: dict, verified: dict) -> None:
    patch = report["patch_receipt"]
    if (report["ok"] is not True or not 0 <= report["best_step"] <= report["steps_run"]
            or patch["ok"] is not True or patch["verify_errors"] != 0
            or patch["disk_delta_bytes"] != 0 or patch["packed_streams_verified_identical"] <= 0
            or patch["weights_sha256"] != verified["weights_sha256"]
            or Path(patch["out_path"]).resolve() != Path(verified["folder"]).resolve()):
        raise ValueError("Healing did not confirm intact packed streams and matching output")


def conversion_arguments(source: Path, out: Path, size: str, phase: str) -> list:
    options = ["--size", size, "--vision", "omit", "--sensitivity-method", "fisher"]
    if phase == "plan":
        return ["plan", str(source), *options, "--json"]
    return ["convert", str(source), str(out / "raw"), *options,
            "--dry-run" if phase == "dry-run" else "--yes"]


def require_plan(plan: dict, source: Path, size: str) -> float:
    summary = plan["summary"]
    resources = summary["conversion_resources"]
    if (plan["format"] != "fitq-plan/1" or Path(plan["model"]).resolve() != source
            or summary["vision_mode"] != "omit" or summary["n_layers"] != 52
            or summary["target_gb"] != float(size[:-1]) or resources["n_gpus"] != 1):
        raise ValueError("Unexpected FITQ plan, check model, budget, vision and GPU settings")
    return float(resources["estimated_scratch_disk_gb"])


def require_dry_run(plan: dict, source: Path, out: Path, size: str, root: Path) -> None:
    stages = {s["name"]: s for s in plan["stages"]}
    if (plan["format"] != "fitq-quantize-plan/2" or plan["model"] != str(source)
            or plan["out"] != str(out / "raw") or plan["work"] != str(out / "raw.work")
            or plan["vision"] != "omit" or plan["fast_conversion"] is not False
            or plan["auto_width_map"]["target_gb"] != float(size[:-1])
            or plan["sensitivity_method"] != "fisher"
            or stages["sensitivity"]["module"] != "fitq.budget.fisher_sens"
            or stages["ingest"]["config"]["specs"] != [str(root / "fitq/text/default_calib.jsonl.gz")]
            or stages["ingest"]["config"]["trust_remote_code"] is not False
            or stages["convert"]["module"] != "fitq.convert.driver"
            or stages["verify"]["module"] != "fitq.verify"):
        raise ValueError("Unexpected dry run, check paths, corpus, Fisher sensitivity and verification")


def corpus_info(root: Path) -> dict:
    info = {}
    roots = set()
    contents = set()
    for split in ("calib", "eval"):
        path = root / f"fitq/text/default_{split}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        keys = {row["root_key"] for row in rows if row.get("root_key")}
        hashes = {
            hashlib.sha256(json.dumps(row.get("text") or row["messages"], sort_keys=True).encode()).digest()
            for row in rows
        }
        domains = sorted({row["category"] for row in rows})
        if len(domains) != 7 or not keys or roots & keys or hashes & contents:
            raise ValueError("Missing domains, root keys or calibration/evaluation overlap")
        roots.update(keys)
        contents.update(hashes)
        info[split] = {"sha256": sha256(path), "domains": domains, "rows": len(rows), "roots": len(keys)}
    return info


def _measurement(report, label):
    text = report["text"]
    metrics = report["metrics"]
    rows = report["per_row"]
    lengths = [row["seq_len"] for row in rows]
    if (report["format"] != "fitq-eval/1" or report["quant_model"] != label
            or report["layers_evaluated"] != 52 or report["tensors_applied"] <= 0
            or report["in_sample_warning"] is not False or report.get("calib_doc_overlap_count", 0) != 0
            or report["score_tokens_mode"] != "all" or report["kl_mask_mode"] != "off"
            or not DIGEST.fullmatch(text["trimmed_ids_sha256"]) or not rows or len(rows) != text["rows"]
            or any(r["row"] != i or r["seq_len"] <= 1 or r["tokens"] != r["seq_len"] - 1
                   for i, r in enumerate(rows))
            or sum(r["tokens"] for r in rows) != report["tokens_evaluated"]
            or report["tokens_evaluated"] != report["total_valid_tokens"]
            or type(metrics["kl_mean"]) not in (int, float)
            or type(metrics["ppl_quant"]) not in (int, float)
            or not math.isfinite(metrics["kl_mean"]) or metrics["kl_mean"] < 0
            or not math.isfinite(metrics["ppl_quant"]) or metrics["ppl_quant"] <= 0):
        raise ValueError(f"Invalid or overlapping {label} evaluation")
    return {
        "kl": metrics["kl_mean"], "ppl": metrics["ppl_quant"], "hc_flips": metrics["hc_flips"],
        "lengths": lengths, "long_pass_skipped": not any(
            p["name"] == "long_16k" for p in text.get("passes", [])
        ),
    }


def select(raw: dict, healed: dict, weights: dict) -> dict:
    if not all(DIGEST.fullmatch(weights[k]) for k in ("raw", "healed")):
        raise ValueError("Missing or invalid weight identity")
    a = _measurement(raw, "raw")
    b = _measurement(healed, "healed")
    if (raw["text"] != healed["text"] or raw["kl_mask_summary"] != healed["kl_mask_summary"]
            or a["lengths"] != b["lengths"]
            or any(raw[k] != healed[k] for k in ("orig_model", "dtype", "activation_route", "batch_size"))):
        raise ValueError("Mismatched token IDs, lengths, masks or settings")
    unchanged = weights["raw"] == weights["healed"]
    prefer_healed = not unchanged and b["kl"] < a["kl"] and b["ppl"] <= a["ppl"]
    return {
        "selected": "healed" if prefer_healed else "raw", "unchanged": unchanged,
        "weights_sha256": weights, "trimmed_ids_sha256": raw["text"]["trimmed_ids_sha256"],
        "raw": a, "healed": b,
    }


def require_pair(match: tuple[bool, str]) -> str:
    ok, detail = match
    if ok is not True or not detail.startswith("pinned:"):
        raise ValueError(f"Assistant is not paired to these weights: {detail}")
    return detail


class Trial:
    def __init__(self, source: Path, out: Path, size: str, root: Path, scope: Path):
        self.source, self.out, self.size = source, out, size
        self.root, self.scope = root, scope

    def execute(self, name: str, arguments: list, as_json: bool = False) -> dict | None:
        output = self.out / (f"{name}.json" if as_json else f"{name}.log")
        errors = self.out / f"{name}.stderr.log"
        command = [sys.executable, "-B", "-P", "-m", "fitq", *map(str, arguments)]
        print("Running", *command, flush=True)
        started = time.monotonic()
        free = shutil.disk_usage(self.out).free
        low = free
        with output.open("xb") as stdout, errors.open("xb") as stderr:
            with subprocess.Popen(command, env={**os.environ, "PYTHONPATH": str(self.root)},
                                  stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr) as job:
                while job.poll() is None:
                    low = min(low, shutil.disk_usage(self.out).free)
                    try:
                        job.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        continue
        save(self.out / f"{name}.resources.json", {
            "argv": command, "exit": job.returncode, "wall_seconds": time.monotonic() - started,
            "free_start": free, "free_min_sampled": low, "free_end": shutil.disk_usage(self.out).free,
            "scope_peak_bytes": int((self.scope / "memory.peak").read_text()),
        })
        if job.returncode:
            raise RuntimeError(f"{name} exited {job.returncode}, see {errors} and {output}")
        return read_json(output) if as_json else None

    def verify(self, name: str) -> dict:
        folder = self.out / name
        receipt = self.execute(f"{name}.verify", ["verify", folder, "--json"], as_json=True)
        require_verified(receipt, folder, drafter=name == "draft")
        return receipt

    def phase(self, phase: str, assistant: Path | None) -> None:
        out = self.out
        if phase in ("plan", "dry-run", "convert"):
            args = conversion_arguments(self.source, out, self.size, phase)
            if phase == "plan":
                require_plan(self.execute(phase, args, True), self.source, self.size)
                return
            scratch = require_plan(read_json(out / "plan.json"), self.source, self.size)
            if phase == "dry-run":
                require_dry_run(self.execute(phase, args, True), self.source, out, self.size, self.root)
                return
            require_dry_run(read_json(out / "dry-run.json"), self.source, out, self.size, self.root)
            require_space(shutil.disk_usage(out).free, scratch)
            self.execute(phase, args)
            self.verify("raw")
        elif phase == "heal":
            self.execute(phase, ["heal", self.source, out / "raw", "--out", out / "healed",
                                 "--work", out / "heal.work", "--report", out / "heal.json"])
            require_healed(read_json(out / "heal.json"), self.verify("healed"))
        elif phase == "select":
            self.compare_builds()
        elif phase == "draft":
            self.draft(assistant)

    def compare_builds(self) -> None:
        out = self.out
        weights = {s: read_json(out / f"{s}.verify.json")["weights_sha256"] for s in ("raw", "healed")}
        reports = {}
        try:
            for label in weights:
                path = out / f"{label}.eval.json"
                self.execute(f"{label}.eval", [
                    "eval", self.source, out / label, "--score-tokens", "all", "--ref-cache", "off", "--out", path,
                ])
                reports[label] = read_json(path)
            selection = select(reports["raw"], reports["healed"], weights)
            paired = self.execute("comparison", [
                "eval-compare", out / "raw.eval.json", out / "healed.eval.json", "--json",
            ], True)
            if (paired["format"] != "fitq-eval-compare/1"
                    or paired["doc_count"] != len(selection["raw"]["lengths"])
                    or paired["trimmed_ids_sha256"] != selection["trimmed_ids_sha256"]):
                raise ValueError("Invalid FITQ paired report")
        except (OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError) as error:
            save(out / "selection.json", {"selected": "raw", "invalid": str(error), "weights_sha256": weights})
            raise
        save(out / "selection.json", selection)

    def draft(self, assistant: Path) -> None:
        from fitq.convert.drafter import pairs

        pin = read_json(PINS)["assistant"]
        files = check_files(assistant, pin["files"])
        selection = read_json(self.out / "selection.json")
        chosen = selection["selected"]
        target = self.out / chosen
        draft = self.out / "draft"
        self.execute("draft", ["drafter", assistant, target, draft, "--linear", "fq4", "--pin-target-weights"])
        verified = self.verify("draft")
        save(self.out / "pair.json", {
            "match": require_pair(pairs(draft, target)), "files_sha256": files,
            "assistant_revision": pin["revision"], "draft_sha256": verified["weights_sha256"],
            "target": str(target), "target_sha256": selection["weights_sha256"][chosen],
        })

    def run(self, protocol: dict, through: str, resume: bool, assistant: Path | None) -> None:
        state = self.out / "protocol.json"
        if resume:
            if read_json(state) != protocol:
                raise ValueError("Cannot resume with different inputs, protocol or budget")
        else:
            self.out.mkdir()
            save(state, protocol)
        previous = sha256(state)
        for phase in PRODUCTS:
            done = self.out / f"{phase}.done.json"
            if resume and done.is_file():
                record = read_json(done)
                if record["previous"] != previous or record["outputs"] != fingerprints(self.out, phase):
                    raise ValueError(f"Changed {phase} outputs, refusing to resume")
                print(f"Rechecked {phase}", flush=True)
            else:
                resume = False
                require_fresh(self.out, phase)
                save(self.out / f"{phase}.started.json", {"previous": previous})
                try:
                    self.phase(phase, assistant)
                finally:
                    if phase in ("heal", "select", "draft"):
                        original = read_json(self.out / "convert.done.json")["outputs"]
                        if original != fingerprints(self.out, "convert"):
                            raise ValueError("Raw conversion changed, isolate this trial")
                save(done, {"previous": previous, "outputs": fingerprints(self.out, phase)})
            if phase == through:
                print(f"Completed through {through} in {self.out}")
                return
            previous = sha256(done)


def run(args: argparse.Namespace) -> None:
    source, out = args.source.resolve(), args.out.resolve()
    assistant = args.assistant.resolve() if args.assistant else None
    if args.out.is_symlink() or (not args.resume and out.exists()):
        raise FileExistsError(f"Choose a fresh output directory or use --resume for a completed stage: {out}")
    if not args.parity.is_file():
        raise ValueError("Run muse_parity.py first and provide its evidence with --parity")
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in (source, assistant) if path):
        raise ValueError("Keep the trial directory separate from source and assistant")
    scope = check_guard()
    root = runtime_root()
    for path in (source, out if args.resume else out.parent):
        device = subprocess.check_output(["findmnt", "-no", "SOURCE", "-T", str(path)], text=True).strip()
        if not device.startswith("/dev/nvme"):
            raise ValueError(f"Expected local NVMe for {path}, found {device}")
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("Expected exactly one visible GPU")
    parity, _ = inputs(source, root)
    require_parity(read_json(args.parity), parity)
    protocol = {
        "parity": parity, "parity_sha256": sha256(args.parity), "size": args.size,
        "out": str(out), "gpu": torch.cuda.get_device_name(), "corpora": corpus_info(root),
    }
    Trial(source, out, args.size, root, scope).run(protocol, args.through, args.resume, assistant)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run guarded FITQ stages on a pinned Muse checkpoint.")
    parser.add_argument("--source", type=Path, required=True, help="Local BF16 checkpoint")
    parser.add_argument("--parity", type=Path, required=True, help="Successful muse_parity.py JSON")
    parser.add_argument("--out", type=Path, required=True, help="New trial directory on local NVMe")
    parser.add_argument("--size", choices=("10G", "9.25G"), default="10G", help="Decimal weight target")
    parser.add_argument("--through", choices=tuple(PRODUCTS), required=True, help="Last stage to run")
    parser.add_argument("--resume", action="store_true", help="Validate and continue a completed stage")
    parser.add_argument("--assistant", type=Path, help="Pinned local assistant directory for draft")
    args = parser.parse_args()
    if args.through == "draft" and args.assistant is None:
        parser.error("--through draft requires --assistant")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, LookupError, TypeError,
            AttributeError, ImportError, subprocess.SubprocessError) as error:
        print(f"Build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
