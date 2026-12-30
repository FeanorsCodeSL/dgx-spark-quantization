import copy
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from muse_build import (
    Trial, conversion_arguments, corpus_info, fingerprints, require_dry_run, require_fresh, require_healed, require_pair,
    require_plan, require_space, require_verified, save, select, sha256,
)


def test_plan_and_conversion_share_decimal_budget_and_full_fisher(tmp_path):
    source, out = tmp_path / "source", tmp_path / "output"
    options = ["--size", "10G", "--vision", "omit", "--sensitivity-method", "fisher"]
    assert conversion_arguments(source, out, "10G", "plan") == ["plan", str(source), *options, "--json"]
    command = ["convert", str(source), str(out / "raw"), *options]
    assert conversion_arguments(source, out, "10G", "dry-run") == [*command, "--dry-run"]
    assert conversion_arguments(source, out, "10G", "convert") == [*command, "--yes"]
    plan = {"format": "fitq-plan/1", "model": str(source), "summary": {
        "n_layers": 52, "vision_mode": "omit", "target_gb": 10,
        "conversion_resources": {"n_gpus": 1, "estimated_scratch_disk_gb": 575.5},
    }}
    assert require_plan(plan, source, "10G") == 575.5
    with pytest.raises(ValueError, match="plan"):
        require_plan(plan, source, "9.25G")


def test_dry_run_requires_bundled_corpus_and_fisher_stage(tmp_path):
    source, out = tmp_path / "source", tmp_path / "trial"
    ingest = {"trust_remote_code": False, "specs": [str(tmp_path / "fitq/text/default_calib.jsonl.gz")]}
    plan = {
        "format": "fitq-quantize-plan/2", "model": str(source), "out": str(out / "raw"),
        "work": str(out / "raw.work"), "vision": "omit", "fast_conversion": False,
        "auto_width_map": {"target_gb": 9.25}, "sensitivity_method": "fisher",
        "stages": [{"name": "ingest", "config": ingest},
                   {"name": "sensitivity", "module": "fitq.budget.fisher_sens"},
                   {"name": "convert", "module": "fitq.convert.driver"},
                   {"name": "verify", "module": "fitq.verify"}],
    }
    require_dry_run(plan, source, out, "9.25G", tmp_path)
    for wrong in ({"sensitivity_method": "fast"}, {"vision": "exact"}, {"out": str(source)}):
        with pytest.raises(ValueError):
            require_dry_run({**plan, **wrong}, source, out, "9.25G", tmp_path)
    ingest["specs"] = ["unreviewed"]
    with pytest.raises(ValueError):
        require_dry_run(plan, source, out, "9.25G", tmp_path)


def test_disk_floor_includes_headroom_and_larger_estimates():
    require_space(675_500_000_000, 575.5)
    with pytest.raises(ValueError, match="NVMe"):
        require_space(675_499_999_999, 300.0)
    with pytest.raises(ValueError, match="NVMe"):
        require_space(675_500_000_000, 600.0)


@pytest.mark.parametrize(("phase", "name"), [
    ("convert", "raw"), ("convert", "raw.work"), ("heal", "healed"), ("heal", "heal.work"),
    ("heal", ".healed.fitq_heal_stage_100.partial"), ("select", "raw.eval.json"), ("draft", "draft"),
])
def test_preexisting_products_and_scratch_are_protected(tmp_path, phase, name):
    occupied = tmp_path / name
    occupied.write_bytes(b"retain")
    with pytest.raises(FileExistsError):
        require_fresh(tmp_path, phase)
    assert occupied.read_bytes() == b"retain"


def test_resume_requires_identical_protocol_and_intact_products(tmp_path):
    trial = Trial(tmp_path / "source", tmp_path, "10G", tmp_path, tmp_path)
    protocol = {"size": "10G"}
    save(tmp_path / "protocol.json", protocol)
    save(tmp_path / "plan.json", {"summary": {"target_gb": 10}})
    save(tmp_path / "plan.done.json", {
        "previous": sha256(tmp_path / "protocol.json"), "outputs": fingerprints(tmp_path, "plan"),
    })
    trial.run(protocol, "plan", True, None)
    with pytest.raises(ValueError, match="protocol"):
        trial.run({"size": "9.25G"}, "plan", True, None)
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed plan"):
        trial.run(protocol, "plan", True, None)


@pytest.fixture
def receipt(tmp_path):
    manifest = tmp_path / "fitq_manifest.json"
    save(manifest, {"meta": {"weights_sha256": "a" * 64, "model": {"model_type": "muse_glimmer", "layers": 52}},
                    "tensors": {"x": {}, "y": {}, "z": {}}})
    return {
        "ok": True, "folder": str(tmp_path), "path": str(manifest), "file_sha256": sha256(manifest),
        "snapshot": "2.0", "weights_sha256": "a" * 64, "errors": [], "is_drafter": False,
        "tensors_total": 3, "payloads_verified": 3, "scales_verified": 2, "sample_decode_checked": 1,
        "folder_checks": {"config.json": "ok", "tokenizer": "ok (tokenizer.json)",
                          "source_files": "verified (3 files)"},
    }


def test_verification_binds_folder_and_manifest(tmp_path, receipt):
    require_verified(receipt, tmp_path)
    with pytest.raises(ValueError, match="identity"):
        require_verified(receipt, tmp_path / "wrong")
    (tmp_path / "fitq_manifest.json").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="identity"):
        require_verified(receipt, tmp_path)


@pytest.mark.parametrize("damage", ["trim", "partial", "vision", "other model"])
def test_valid_receipt_for_wrong_model_is_insufficient(tmp_path, receipt, damage):
    manifest = Path(receipt["path"])
    data = json.loads(manifest.read_bytes())
    if damage in ("trim", "partial"):
        data["meta"][damage] = {"layers": [0]}
    elif damage == "vision":
        data["tensors"]["x"]["role"] = "vision"
    else:
        data["meta"]["model"]["model_type"] = "other"
    manifest.write_bytes(json.dumps(data).encode())
    with pytest.raises(ValueError):
        require_verified({**receipt, "file_sha256": sha256(manifest)}, tmp_path)


@pytest.mark.parametrize(("field", "bad"), [
    ("payloads_verified", 2), ("sample_decode_checked", 0), ("scales_verified", 0),
    ("tensors_total", 0), ("ok", False), ("errors", ["scan failed"]), ("folder_checks", {}),
    ("weights_sha256", ""), ("sample_decode_checked", True),
])
def test_incomplete_receipts_fail_closed(tmp_path, receipt, field, bad):
    with pytest.raises(ValueError):
        require_verified({**receipt, field: bad}, tmp_path)


def test_standalone_drafter_needs_fq4_and_exact_weight_pairing(tmp_path, receipt):
    manifest = Path(receipt["path"])
    data = json.loads(manifest.read_bytes())
    data["meta"]["drafter"] = {"linear": "fq4"}
    manifest.write_bytes(json.dumps(data).encode())
    draft = {**receipt, "is_drafter": True, "folder_checks": {}, "codes": {"fq4": 3},
             "file_sha256": sha256(manifest)}
    require_verified(draft, tmp_path, drafter=True)
    assert require_pair((True, "pinned: model_type=muse_glimmer")).startswith("pinned:")
    with pytest.raises(ValueError):
        require_verified({**draft, "codes": {"fq6": 3}}, tmp_path, drafter=True)
    for mismatch in ((True, "generic: matching config"), (False, "weights_sha256 differs")):
        with pytest.raises(ValueError, match="paired"):
            require_pair(mismatch)


def test_healing_requires_unchanged_packed_codes_and_verified_scales(receipt):
    patch = {"ok": True, "verify_errors": 0, "disk_delta_bytes": 0, "packed_streams_verified_identical": 2,
             "weights_sha256": receipt["weights_sha256"], "out_path": receipt["folder"]}
    report = {"ok": True, "best_step": 0, "steps_run": 60, "patch_receipt": patch}
    require_healed(report, receipt)
    for damage in ({"packed_streams_verified_identical": 0}, {"weights_sha256": "b" * 64}, {"disk_delta_bytes": 7}):
        with pytest.raises(ValueError, match="packed streams"):
            require_healed({**report, "patch_receipt": {**patch, **damage}}, receipt)


@pytest.fixture
def results():
    raw = {
        "format": "fitq-eval/1", "orig_model": "base", "quant_model": "raw", "layers_evaluated": 52,
        "tensors_applied": 3, "dtype": "bf16", "activation_route": "a8", "batch_size": 1,
        "in_sample_warning": False, "score_tokens_mode": "all", "kl_mask_mode": "off",
        "kl_mask_summary": {"scored_tokens": 2}, "tokens_evaluated": 2, "total_valid_tokens": 2,
        "text": {"trimmed_ids_sha256": "a" * 64, "rows": 1}, "per_row": [{"row": 0, "tokens": 2, "seq_len": 3}],
        "metrics": {"kl_mean": 0.3, "ppl_quant": 5.2, "hc_flips": 1},
    }
    healed = copy.deepcopy(raw)
    healed["quant_model"] = "healed"
    healed["metrics"]["kl_mean"] = 0.2
    return raw, healed, {"raw": "b" * 64, "healed": "c" * 64}


def test_failed_heal_still_detects_raw_modification(tmp_path, monkeypatch):
    out = tmp_path / "trial"
    trial = Trial(tmp_path / "source", out, "10G", tmp_path, tmp_path)

    def simulate_phase(phase, assistant):
        if phase in ("plan", "dry-run"):
            save(out / f"{phase}.json", {})
        elif phase == "convert":
            (out / "raw").mkdir()
            (out / "raw" / "weights").write_bytes(b"original")
            save(out / "raw.verify.json", {})
        elif phase == "heal":
            (out / "raw" / "weights").write_bytes(b"changed")
            raise RuntimeError("interrupted heal")

    monkeypatch.setattr(trial, "phase", simulate_phase)
    with pytest.raises(ValueError, match="Raw conversion changed"):
        trial.run({"size": "10G"}, "heal", False, None)
    assert not (out / "heal.done.json").exists()


def test_mismatched_comparison_records_raw_fallback_and_fails(tmp_path, monkeypatch, results):
    raw, healed, weights = results
    trial = Trial(tmp_path / "source", tmp_path, "10G", tmp_path, tmp_path)
    healed["text"]["trimmed_ids_sha256"] = "d" * 64
    for name, digest in weights.items():
        save(tmp_path / f"{name}.verify.json", {"weights_sha256": digest})

    def evaluate(name, arguments):
        save(arguments[-1], {"raw.eval": raw, "healed.eval": healed}[name])

    monkeypatch.setattr(trial, "execute", evaluate)
    with pytest.raises(ValueError, match="Mismatched token IDs"):
        trial.compare_builds()
    record = json.loads((tmp_path / "selection.json").read_bytes())
    assert record["selected"] == "raw" and "Mismatched token IDs" in record["invalid"]
    assert record["weights_sha256"] == weights


def test_healed_needs_changed_weights_lower_kl_and_no_perplexity_loss(results):
    raw, healed, weights = results
    result = select(raw, healed, weights)
    assert result["selected"] == "healed"
    assert result["healed"]["long_pass_skipped"] and result["healed"]["lengths"] == [3]
    assert select(raw, healed, {**weights, "healed": weights["raw"]})["selected"] == "raw"
    healed["metrics"]["ppl_quant"] = 5.3
    assert select(raw, healed, weights)["selected"] == "raw"
    healed["metrics"].update(ppl_quant=5.1, kl_mean=0.3)
    assert select(raw, healed, weights)["selected"] == "raw"


@pytest.mark.parametrize("damage", ["overlap", "ids", "mask", "length", "nan", "empty"])
def test_invalid_comparisons_cannot_promote_healing(results, damage):
    raw, healed, weights = results
    if damage == "overlap":
        healed["calib_doc_overlap_count"] = 1
    elif damage == "ids":
        healed["text"]["trimmed_ids_sha256"] = "d" * 64
    elif damage == "mask":
        healed["kl_mask_mode"] = "auto"
    elif damage == "length":
        healed["per_row"][0]["tokens"] = 1
    elif damage == "nan":
        healed["metrics"]["ppl_quant"] = float("nan")
    else:
        healed["per_row"].clear()
    with pytest.raises(ValueError):
        select(raw, healed, weights)


@pytest.mark.parametrize("overlap", ["root", "content", "none"])
def test_held_out_corpus_rejects_repeated_calibration_data(tmp_path, overlap):
    folder = tmp_path / "fitq/text"
    folder.mkdir(parents=True)
    for split in ("calib", "eval"):
        with gzip.open(folder / f"default_{split}.jsonl.gz", "wt") as stream:
            for index in range(7):
                stream.write(json.dumps({
                    "category": str(index), "root_key": str(index) if overlap == "root" else split + str(index),
                    "text": "same" if overlap == "content" else split + str(index),
                }) + "\n")
    if overlap == "none":
        assert corpus_info(tmp_path)["eval"]["rows"] == 7
    else:
        with pytest.raises(ValueError, match="overlap"):
            corpus_info(tmp_path)


def test_build_cli_rejects_missing_parity_before_creating_trial(tmp_path):
    trial = tmp_path / "trial"
    result = subprocess.run([
        sys.executable, "-B", str(Path(__file__).with_name("muse_build.py")),
        "--source", str(tmp_path), "--out", str(trial), "--parity", str(tmp_path / "missing.json"),
        "--through", "convert",
    ], capture_output=True, text=True)
    assert result.returncode == 1 and "muse_parity.py" in result.stderr
    assert not trial.exists()
