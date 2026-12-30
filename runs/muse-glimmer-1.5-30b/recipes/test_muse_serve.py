import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import muse_build
import muse_serve as serve


def options(tmp_path: Path, mode: str, *extra: str):
    return serve.parser().parse_args([
        "--lightning", str(tmp_path / "source"), "--bin-dir", str(tmp_path / "bin"),
        "--checkpoint", str(tmp_path / "weights"), "--format", mode, "--model", "muse-test",
        "--output", str(tmp_path / "launch.json"), *extra,
    ])


def test_reference_runs_one_slot_with_gpu_embeddings_and_no_draft(tmp_path):
    launch = serve.launch_settings(options(tmp_path, "bf16"))
    argv = launch["argv"]
    assert Path(argv[0]) == tmp_path / "bin" / "hdlab-serve"
    assert Path(argv[argv.index("--profile") + 1]).name == "glimmer15_bf16_tp1_e1.toml"
    assert argv[argv.index("--checkpoint") + 1] == str(tmp_path / "weights")
    assert argv[argv.index("--model") + 1] == launch["model"] == "muse-test"
    assert argv[argv.index("--listen") + 1] == "127.0.0.1:8080"
    assert argv[argv.index("--slots") + 1] == "1"
    assert argv[argv.index("--kv-format") + 1] == "rht_int8_kv"
    assert argv[argv.index("--max-vram") + 1] == "max"
    assert {"--no-vision", "--no-draft", "--no-host-embed", "--no-vram-state-offload"} <= set(argv)
    assert "--drafter" not in argv


def test_fitq_simulation_has_explicit_placement_and_no_implicit_draft(tmp_path):
    launch = serve.launch_settings(options(tmp_path, "fitq"))
    argv = launch["argv"]
    assert launch["memory_test"] == "simulation"
    assert argv[argv.index("--max-vram") + 1] == "11g"
    assert Path(argv[argv.index("--profile") + 1]).name == "glimmer15_fitq20_dflash2_tp1_auto.toml"
    assert "--host-embed" in argv and "--no-draft" in argv
    assert "--drafter" not in argv
    assert argv[argv.index("--context") + 1] == "65536"
    assert argv[argv.index("--max-model-len") + 1] == "65536"


def test_launch_requires_the_assistant_to_pin_the_verified_target(tmp_path, monkeypatch):
    target, draft = tmp_path / "target", tmp_path / "draft"
    digests = {target: "a" * 64, draft: "b" * 64}
    verifier = SimpleNamespace(__file__=str(tmp_path / "fitq" / "verify.py"),
                               verify_target=lambda path: {"weights_sha256": digests[path]})
    pairing = SimpleNamespace(pairs=lambda *_: (True, "generic: matching config"))
    monkeypatch.setitem(sys.modules, "fitq", SimpleNamespace(verify=verifier))
    monkeypatch.setitem(sys.modules, "fitq.convert.drafter", pairing)
    monkeypatch.setattr(serve, "check_revision", lambda *_: None)
    monkeypatch.setattr(muse_build, "require_verified", lambda *_: None)
    monkeypatch.setenv("HXFILE_VERIFIED", "")
    with pytest.raises(ValueError, match="paired"):
        serve.check_fitq(target, draft)
    pairing.pairs = lambda *_: (True, "pinned: matching weights")
    assert serve.check_fitq(target, draft) == (digests[target], digests[draft])


def test_fitq_draft_sets_both_context_caps_and_exposes_overrides(tmp_path):
    drafter = str(tmp_path / "draft")
    args = options(tmp_path, "fitq", "--drafter", drafter, "--no-host-embed",
                   "--max-vram", "16384m", "--context", "16384", "--base-url", "http://127.0.0.1:19090")
    launch = serve.launch_settings(args)
    argv = launch["argv"]
    assert argv[argv.index("--drafter") + 1] == launch["drafter"] == drafter
    assert "--no-draft" not in argv and "--no-host-embed" in argv
    assert argv[argv.index("--listen") + 1] == "127.0.0.1:19090"
    assert argv[argv.index("--context") + 1] == argv[argv.index("--max-model-len") + 1] == "16384"
    assert argv[argv.index("--max-vram") + 1] == "16384m"


@pytest.mark.parametrize("extra", [
    ("--host-embed",), ("--drafter", "assistant"), ("--max-vram", "0g"),
    ("--context", "4096"), ("--context", "65537"), ("--model", " "),
])
def test_invalid_reference_settings_are_rejected_before_launch(tmp_path, extra):
    with pytest.raises(ValueError):
        serve.launch_settings(options(tmp_path, "bf16", *extra))


@pytest.mark.parametrize("url", [
    "http://0.0.0.0:8080", "http://127.0.0.1:8080@remote.example", "http://127.0.0.1:65536",
    "http://localhost:8080", "http://127.0.0.1:0", "http://127.0.0.1:8080/v1",
])
def test_unsafe_or_ambiguous_endpoint_is_rejected(tmp_path, url):
    with pytest.raises(ValueError, match="127.0.0.1"):
        serve.launch_settings(options(tmp_path, "fitq", "--base-url", url))


def test_same_target_and_drafter_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        serve.launch_settings(options(tmp_path, "fitq", "--drafter", str(tmp_path / "weights")))


def test_existing_launch_proof_is_preserved(tmp_path):
    args = options(tmp_path, "bf16")
    args.output.write_text("first session")
    with pytest.raises(ValueError, match="fresh"):
        serve.launch(args)
    assert args.output.read_text() == "first session"


@pytest.mark.parametrize("target", ["weights", "draft"])
def test_launch_evidence_cannot_be_written_into_either_model(tmp_path, target):
    args = options(tmp_path, "fitq", "--drafter", str(tmp_path / "draft"),
                   "--output", str(tmp_path / target / "launch.json"))
    with pytest.raises(ValueError, match="outside"):
        serve.launch(args)


@pytest.mark.parametrize(("key", "invalid"), [
    ("memory.high", "max"), ("memory.max", str(113 << 30)), ("memory.swap.max", "1"), ("pids.max", "512"),
])
def test_kernel_limits_must_be_guarded_in_launch_scope(tmp_path, key, invalid):
    membership = tmp_path / "membership"
    membership.write_text("0::/user.slice/muse.scope\n")
    group = tmp_path / "user.slice" / "muse.scope"
    group.mkdir(parents=True)
    for field, value in {"memory.high": 100 << 30, "memory.max": 112 << 30,
                         "memory.swap.max": 0, "pids.max": "max"}.items():
        (group / field).write_text(f"{value}\n")
    assert serve.memory_scope(membership, tmp_path) == group
    (group / key).write_text(invalid)
    with pytest.raises(ValueError, match="run_under_memcap"):
        serve.memory_scope(membership, tmp_path)


def test_effective_template_prefers_tokenizer_config_and_checks_tokenizer(tmp_path, monkeypatch):
    template = b"<|start|>system<|message|><|eot|>"
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"{}")
    monkeypatch.setattr(serve, "TEMPLATE_SHA256", hashlib.sha256(template).hexdigest())
    monkeypatch.setattr(serve, "TOKENIZER_SHA256", hashlib.sha256(b"{}").hexdigest())
    (tmp_path / "chat_template.jinja").write_bytes(template)
    config = tmp_path / "tokenizer_config.json"
    config.write_text("{}")
    serve.check_tokenizer(tmp_path)
    config.write_text(json.dumps({"chat_template": "other"}))
    with pytest.raises(ValueError, match="template"):
        serve.check_tokenizer(tmp_path)
    config.write_text(json.dumps({"chat_template": template.decode()}))
    tokenizer.write_bytes(b"changed")
    with pytest.raises(ValueError, match="tokenizer"):
        serve.check_tokenizer(tmp_path)
