import argparse
import gc
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path

LENGTHS = (32, 2048, 2049)
PINS = Path(__file__).with_name("muse_source.json")
FITQ = "96a9c26270c7af8ac18615ee94e4cc1f45f9fd1f"
RUNTIME_SHA256 = "8c4ebd4581747b386bde6657656546812e2841b8d032f15bb42497601dac1858"
VERSIONS = {
    "torch": "2.10.0+cu130", "transformers": "5.27.1", "tokenizers": "0.23.3",
    "safetensors": "0.8.0", "numpy": "2.6.0", "triton": "3.6.0", "ninja": "1.13.2",
}
LIMITS = {"memory.max": str(112 << 30), "memory.high": str(100 << 30),
          "memory.swap.max": "0", "pids.max": "max"}


def read_json(path: Path) -> dict:
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return document


def check_files(source: Path, files: dict) -> dict:
    actual = {p.name for p in source.iterdir() if p.suffix in (".safetensors", ".bin", ".json", ".jinja", ".py")}
    if actual != files.keys():
        raise ValueError(f"{source}: missing or unexpected model files {sorted(actual ^ files.keys())}")
    digests = {}
    for name, (size, expected) in files.items():
        path = source / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"{path}: wrong size, expected {size} bytes")
        sha = hashlib.sha256()
        git = hashlib.sha1(f"blob {size}\0".encode()) if len(expected) == 40 else None
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                sha.update(chunk)
                if git is not None:
                    git.update(chunk)
        if (git or sha).hexdigest() != expected:
            raise ValueError(f"{path}: digest mismatch")
        digests[name] = sha.hexdigest()
    return digests


def check_index(source: Path, count: int = 1436) -> None:
    index = read_json(source / "model.safetensors.index.json")
    weights = index["weight_map"]
    shards = {p.name for p in source.glob("*.safetensors")}
    if len(weights) != count or set(weights.values()) != shards:
        raise ValueError("Incomplete checkpoint index or incorrect shard set")
    payload = 0
    for name in sorted(shards):
        shard = source / name
        with shard.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= min(shard.stat().st_size - 8, 100_000_000):
                raise ValueError(f"{name}: invalid header size")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        if set(header) != {key for key, path in weights.items() if path == name}:
            raise ValueError(f"{name}: tensor names disagree with index")
        offset = 0
        for tensor in sorted(header.values(), key=lambda t: t["data_offsets"]):
            start, end = tensor["data_offsets"]
            if tensor["dtype"] != "BF16" or start != offset or end - start != math.prod(tensor["shape"]) * 2:
                raise ValueError(f"{name}: invalid BF16 tensor layout")
            offset = end
        if 8 + size + offset != shard.stat().st_size:
            raise ValueError(f"{name}: invalid payload size")
        payload += offset
    if payload != index["metadata"]["total_size"]:
        raise ValueError("Payload size disagrees with index")


def check_guard(scope: Path | None = None) -> Path:
    if scope is None:
        group = Path("/proc/self/cgroup").read_text().strip()
        if not group.startswith("0::/") or not group.endswith(".scope"):
            raise ValueError("Run under tools/run_under_memcap.sh in a cgroup v2 scope")
        scope = Path("/sys/fs/cgroup") / group[4:]
    for name, expected in LIMITS.items():
        actual = (scope / name).read_text().strip()
        if actual != expected:
            raise ValueError(f"{scope / name}: expected {expected}, found {actual}")
    return scope


def runtime_root() -> Path:
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", FITQ_TRUST_REMOTE_CODE="0")
    spec = importlib.util.find_spec("fitq")
    if not spec or not spec.origin:
        raise ValueError("Put the pinned FITQ checkout on PYTHONPATH")
    root = Path(spec.origin).resolve().parents[1]
    digest = hashlib.sha256()
    for package in ("fitq", "reader2"):
        for path in sorted((root / package).rglob("*"), key=lambda p: p.as_posix()):
            if path.is_file() and path.suffix not in {".pyc", ".pyo"}:
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != RUNTIME_SHA256:
        raise ValueError(f"Expected clean FITQ {FITQ} with reader2, found {digest.hexdigest()} in {root}")
    for package, version in VERSIONS.items():
        actual = importlib.metadata.version(package)
        if actual != version:
            raise ValueError(f"Expected {package} {version}, found {actual}")
    return root


def token_prefix(records, encode) -> list[int]:
    ids = []
    for line in records:
        row = json.loads(line)
        text = row.get("text") or "\n".join(
            message["content"] for message in row["messages"] if isinstance(message.get("content"), str)
        )
        ids.extend(encode(text, add_special_tokens=False).ids)
        if len(ids) >= LENGTHS[-1]:
            return ids[:LENGTHS[-1]]
    raise ValueError("Fewer than 2,049 evaluation tokens")


def inputs(source: Path, root: Path) -> tuple[dict, list[int]]:
    from tokenizers import Tokenizer

    pin = read_json(PINS)["source"]
    files = check_files(source, pin["files"])
    check_index(source)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    with gzip.open(root / "fitq/text/default_eval.jsonl.gz", "rt", encoding="utf-8") as records:
        ids = token_prefix(records, tokenizer.encode)
    protocol = {
        "source": str(source), "revision": pin["revision"], "files_sha256": files,
        "fitq": FITQ, "runtime_sha256": RUNTIME_SHA256, "versions": VERSIONS,
        "mode": "bf16-sdpa-no-cache", "layers": 52, "seed": 42,
        "vocab": read_json(source / "config.json")["text_config"]["vocab_size"],
        "ids_sha256": [hashlib.sha256(struct.pack(f"<{n}q", *ids[:n])).hexdigest() for n in LENGTHS],
    }
    return protocol, ids


def compare(reference: bytes, adapter: bytes, vocab: int) -> dict:
    if len(reference) != len(adapter) or len(reference) != vocab * 4 or vocab <= 0:
        raise ValueError("Expected one complete final-position logit vector")
    left, right = memoryview(reference).cast("f"), memoryview(adapter).cast("f")
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in zip(left, right)):
        raise ValueError("Nonfinite logits")
    return {
        "reference_sha256": hashlib.sha256(reference).hexdigest(),
        "adapter_sha256": hashlib.sha256(adapter).hexdigest(),
        "reference_top": max(range(vocab), key=left.__getitem__),
        "adapter_top": max(range(vocab), key=right.__getitem__),
        "max_error": max(abs(x - y) for x, y in zip(left, right)),
    }


def require_parity(evidence: dict, protocol: dict) -> None:
    if evidence.get("protocol") != protocol:
        raise ValueError("Parity provenance differs from current source, protocol or environment")
    rows = evidence["comparisons"]
    if [row["length"] for row in rows] != list(LENGTHS):
        raise ValueError("Missing or repeated parity lengths")
    for row in rows:
        digest, top = row["reference_sha256"], row["reference_top"]
        if (not re.fullmatch("[a-f0-9]{64}", digest) or row["adapter_sha256"] != digest
                or type(top) is not int or not 0 <= top < protocol["vocab"]
                or type(row["adapter_top"]) is not int or row["adapter_top"] != top
                or type(row["max_error"]) not in (int, float) or row["max_error"] != 0):
            raise ValueError(f"Logit mismatch at {row['length']} tokens, maximum error {row['max_error']}")


def _vector(logits, vocab):
    if tuple(logits.shape) != (1, 1, vocab):
        raise ValueError(f"Unexpected logits shape {tuple(logits.shape)}")
    return logits.float().cpu().contiguous().numpy().tobytes()


def _reference(source, tokens, vocab):
    import torch
    from transformers import MuseGlimmerForConditionalGeneration

    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        source, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval().to("cuda:0")
    return [
        _vector(model(input_ids=t, use_cache=False, logits_to_keep=1).logits, vocab)
        for t in tokens
    ]


def _adapter(source, tokens, vocab):
    import torch
    from fitq.convert.families.decoder import DecoderArch

    arch = DecoderArch(source, device="cuda:0", dtype=torch.bfloat16)
    if arch.n_layers != 52 or arch.layer_types.count("full_attention") != 13:
        raise ValueError("Expected 52 blocks including 13 full-attention layers")
    states = [arch.embed(t) for t in tokens]
    for index in range(arch.n_layers):
        layer = arch.build_layer(index).eval()
        states = [arch.run_layer(layer, index, state) for state in states]
        del layer
    head = arch.head_weight().to("cuda:0", dtype=torch.bfloat16)
    return [_vector(arch.logits(arch.final(state)[:, -1:, :], head), vocab) for state in states]


def run(source: Path, out: Path) -> None:
    start = time.monotonic()
    if not source.is_dir() or out.is_relative_to(source):
        raise ValueError("Use an existing local checkpoint and a separate output file")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a fresh parity report path: {out}")
    if not out.parent.is_dir():
        raise NotADirectoryError(f"Missing report directory: {out.parent}")
    scope = check_guard()
    root = runtime_root()
    protocol, ids = inputs(source, root)
    import fitq
    import torch

    if torch.cuda.device_count() != 1 or fitq.__version__ != "2.0.4":
        raise ValueError("Expected exactly one visible GPU and FITQ 2.0.4")
    torch.manual_seed(protocol["seed"])
    torch.set_grad_enabled(False)
    tokens = [torch.tensor([ids[:n]], device="cuda:0") for n in LENGTHS]
    vocab = protocol["vocab"]
    print("Computing Transformers conditional reference", flush=True)
    reference = _reference(source, tokens, vocab)
    gc.collect()
    torch.cuda.empty_cache()
    print("Streaming all FITQ decoder blocks", flush=True)
    adapter = _adapter(source, tokens, vocab)
    evidence = {
        "protocol": protocol, "gpu": torch.cuda.get_device_name(),
        "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
        "scope_peak_bytes": int((scope / "memory.peak").read_text()),
        "comparisons": [{"length": n, **compare(a, b, vocab)}
                        for n, a, b in zip(LENGTHS, reference, adapter, strict=True)],
        "elapsed_seconds": time.monotonic() - start,
    }
    serialized = json.dumps(evidence, indent=2, allow_nan=False)
    with out.open("x", encoding="utf-8") as report:
        report.write(serialized)
    require_parity(evidence, protocol)
    print(f"Exact parity at {LENGTHS}, evidence in {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check pinned Muse files and BF16 final logits under the Spark guard.")
    parser.add_argument("--source", type=Path, required=True, help="Local Muse checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="New parity JSON")
    args = parser.parse_args()
    try:
        run(args.source.resolve(), args.out.parent.resolve() / args.out.name)
    except (OSError, ValueError, RuntimeError, LookupError, TypeError, ImportError) as error:
        print(f"Parity failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
