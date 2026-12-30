import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import muse_parity as parity
from muse_parity import (
    LENGTHS, LIMITS, check_files, check_guard, check_index, compare, require_parity, token_prefix,
)


@pytest.fixture
def checkpoint(tmp_path):
    header = json.dumps({"weight": {"shape": [1], "data_offsets": [0, 2], "dtype": "BF16"}}).encode()
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(struct.pack("<Q", len(header)) + header + b"\x80\x3f")
    index = tmp_path / "model.safetensors.index.json"
    index.write_bytes(json.dumps({"metadata": {"total_size": 2}, "weight_map": {"weight": shard.name}}).encode())
    data = index.read_bytes()
    return tmp_path, {
        shard.name: [shard.stat().st_size, hashlib.sha256(shard.read_bytes()).hexdigest()],
        index.name: [len(data), hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()],
    }


def test_checkpoint_matches_both_digest_schemes_and_tensor_offsets(checkpoint):
    source, files = checkpoint
    hashes = check_files(source, files)
    assert hashes == {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in files}
    check_index(source, count=1)


@pytest.mark.parametrize("damage", ["missing", "extra", "altered payload", "altered metadata"])
def test_checkpoint_rejects_unpinned_content(checkpoint, damage):
    source, files = checkpoint
    shard = source / "model.safetensors"
    if damage == "missing":
        shard.rename(source / "ignored")
    elif damage == "extra":
        (source / "other.safetensors").write_bytes(b"")
    elif damage == "altered payload":
        shard.write_bytes(shard.read_bytes()[:-1] + b"\0")
    else:
        index = source / "model.safetensors.index.json"
        index.write_bytes(index.read_bytes().replace(b"weight", b"WEIGHT"))
    with pytest.raises(ValueError):
        check_files(source, files)


@pytest.mark.parametrize("damage", ["key", "range", "dtype", "trailing"])
def test_index_rejects_ambiguous_tensor_layout(checkpoint, damage):
    source, _ = checkpoint
    shard = source / "model.safetensors"
    data = shard.read_bytes()
    if damage == "key":
        data = data.replace(b"weight", b"other_")
    elif damage == "range":
        data = data.replace(b"[0, 2]", b"[1, 2]")
    elif damage == "dtype":
        data = data.replace(b"BF16", b"FP16")
    else:
        data += b"!"
    shard.write_bytes(data)
    with pytest.raises(ValueError):
        check_index(source, count=1)


def test_pilot_prefix_keeps_record_order_and_one_token_beyond_boundary():
    rows = [json.dumps({"text": "a" * 2047}), json.dumps({
        "messages": [{"content": "b"}, {"content": None}, {"content": "c"}],
    })]

    def encode(text, *, add_special_tokens):
        return SimpleNamespace(ids=[0] if add_special_tokens else list(text.encode()))

    assert token_prefix(rows, encode) == list(b"a" * 2047 + b"b\n")
    with pytest.raises(ValueError, match="2,049"):
        token_prefix(rows[:1], encode)


def test_exact_logit_vectors_at_each_boundary_require_matching_protocol():
    protocol = {"vocab": 2, "revision": "A"}
    vector = struct.pack("<ff", -0.5, 1)
    result = compare(vector, vector, 2)
    assert result["reference_top"] == result["adapter_top"] == 1
    assert result["max_error"] == 0
    evidence = {"protocol": protocol, "comparisons": [{"length": n, **result} for n in LENGTHS]}
    require_parity(evidence, protocol)
    with pytest.raises(ValueError, match="provenance"):
        require_parity(evidence, {**protocol, "revision": "B"})
    evidence["comparisons"].pop()
    with pytest.raises(ValueError, match="length"):
        require_parity(evidence, protocol)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -float("inf")])
def test_nonfinite_logits_prevent_parity(value):
    with pytest.raises(ValueError, match="Nonfinite"):
        compare(struct.pack("<f", value), struct.pack("<f", 0), 1)


@pytest.mark.parametrize("vector", [(0, 1), (2, 1), (-0.0, 0.5)])
def test_different_logits_fail_even_when_argmax_or_absolute_error_agree(vector):
    result = compare(struct.pack("<ff", 0, 0.5), struct.pack("<ff", *vector), 2)
    protocol = {"vocab": 2}
    with pytest.raises(ValueError, match="Logit mismatch"):
        require_parity({"protocol": protocol, "comparisons": [
            {"length": n, **result} for n in LENGTHS
        ]}, protocol)


def test_partial_vector_is_not_a_valid_comparison():
    with pytest.raises(ValueError, match="complete"):
        compare(struct.pack("<f", 1), struct.pack("<f", 1), 2)


def test_effective_guard_checks_kernel_values(tmp_path):
    for name, value in LIMITS.items():
        (tmp_path / name).write_text(value + "\n")
    assert check_guard(tmp_path) == tmp_path
    (tmp_path / "memory.max").write_text("max")
    with pytest.raises(ValueError, match="memory.max"):
        check_guard(tmp_path)


def test_rejected_checkpoint_leaves_report_destination_available(tmp_path, monkeypatch):
    source = tmp_path / "empty"
    source.mkdir()
    out = tmp_path / "parity.json"
    monkeypatch.setattr(parity, "check_guard", lambda: tmp_path)
    monkeypatch.setattr(parity, "runtime_root", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=None))
    for _ in range(2):
        with pytest.raises(ValueError, match="missing or unexpected"):
            parity.run(source, out)
        assert not out.exists()
    out.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        parity.run(source, out)
    assert out.read_bytes() == b"existing"


def test_parity_cli_rejects_missing_local_weights_without_creating_report(tmp_path):
    output = tmp_path / "missing.json"
    command = [sys.executable, "-B", str(Path(__file__).with_name("muse_parity.py")),
               "--source", str(tmp_path / "missing"), "--out", str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1 and "existing local checkpoint" in result.stderr
    assert not output.exists()
