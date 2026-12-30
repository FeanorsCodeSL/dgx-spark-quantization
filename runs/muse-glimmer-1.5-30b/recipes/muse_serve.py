import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys


LIGHTNING_REVISION = "462ced3b446cc386b26f880643f13de838701a8a"
FITQ_REVISION = "96a9c26270c7af8ac18615ee94e4cc1f45f9fd1f"
RENDERER_SHA256 = "ae5bf524bf717b0c3a16d3f9e7d57be3aaea39fd983694f2b76ba8d205e8d0ab"
TEMPLATE_SHA256 = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
TOKENIZER_SHA256 = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
PROFILES = {
    "bf16": ("glimmer15_bf16_tp1_e1.toml", "1872859215c069f722ddffe31a62aabb1424936cfe872d01e10165d4de10b9c7"),
    "fitq": ("glimmer15_fitq20_dflash2_tp1_auto.toml", "0fdece1474d4388c403cec429a4907a5976a7d67f1effb88f0f58e01866e4f51"),
}
KV_FORMAT = "rht_int8_kv"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def loopback_port(base_url: str) -> int:
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})", base_url)
    require(match is not None and int(match[1]) <= 65535, "use http://127.0.0.1:PORT without a path")
    return int(match[1])


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_destination(path: Path, checkpoint: Path, drafter: Path | None = None) -> None:
    for folder in (checkpoint, drafter):
        require(folder is None or not path.resolve().is_relative_to(folder.resolve()),
                f"keep evidence outside the checkpoint directory {folder}")
    require(not path.exists(), f"choose a fresh evidence file, {path} exists")


def check_tokenizer(folder: Path) -> None:
    require(sha256(folder / "tokenizer.json") == TOKENIZER_SHA256, "wrong Muse tokenizer.json")
    config = json.loads((folder / "tokenizer_config.json").read_bytes())
    template = config.get("chat_template")
    if template is None:
        template = (folder / "chat_template.jinja").read_bytes().decode("utf-8")
    require(isinstance(template, str) and hashlib.sha256(template.encode()).hexdigest() == TEMPLATE_SHA256,
            "Lightning's effective chat template does not match the pinned Muse checkpoint")
    require(all(marker in template for marker in ("<|start|>", "<|message|>", "<|eot|>")),
            "Lightning cannot detect the Muse template")


def check_revision(root: Path, expected: str) -> None:
    rev = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    require(rev == expected, f"expected {root} at {expected}, found {rev}")


def check_bf16(folder: Path) -> str:
    from muse_parity import check_files, check_index

    manifest = json.loads(Path(__file__).with_name("muse_source.json").read_bytes())
    digests = check_files(folder, manifest["source"]["files"])
    check_index(folder)
    shards = {name: digest for name, digest in digests.items() if name.endswith(".safetensors")}
    require(bool(shards), "no BF16 shard digests")
    return hashlib.sha256(json.dumps(shards, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_fitq(folder: Path, drafter: Path | None) -> tuple[str, str | None]:
    from fitq import verify
    from fitq.convert.drafter import pairs
    from muse_build import require_pair, require_verified

    check_revision(Path(verify.__file__).resolve().parents[1], FITQ_REVISION)
    os.environ["HXFILE_VERIFIED"] = ""

    def verify_weights(path: Path, is_drafter: bool) -> str:
        receipt = verify.verify_target(path)
        require_verified(receipt, path, is_drafter)
        return receipt["weights_sha256"]

    target = verify_weights(folder, False)
    if drafter is None:
        return target, None
    draft = verify_weights(drafter, True)
    require_pair(pairs(drafter, folder))
    return target, draft


def memory_scope(membership: Path = Path("/proc/self/cgroup"), mount: Path = Path("/sys/fs/cgroup")) -> Path:
    cgroup = membership.read_text().splitlines()
    relative = next((line[4:] for line in cgroup if line.startswith("0::/")), "")
    require(bool(relative), "run under tools/run_under_memcap.sh on Linux with cgroup v2")
    scope = mount / relative
    high, maximum, swap, tasks = ((scope / key).read_text().strip()
                                  for key in ("memory.high", "memory.max", "memory.swap.max", "pids.max"))
    require(high.isdecimal() and maximum.isdecimal() and 0 < int(high) <= 100 << 30
            and int(high) <= int(maximum) <= 112 << 30 and swap == "0" and tasks == "max",
            "expected tools/run_under_memcap.sh with no swap, unlimited tasks and at most 100G high / 112G max")
    return scope


def check_backend(binary: Path, backend: Path, env: dict[str, str]) -> None:
    linked = subprocess.check_output(["ldd", binary], text=True, env=env)
    require("not found" not in linked and f"libhdlab_backend.so => {backend} (" in linked,
            f"{binary} must link to {backend}, check HDLAB_BACKEND_LIB_DIR and LD_LIBRARY_PATH")
    sections = subprocess.check_output(["readelf", "-SW", backend], text=True)
    require(".nv_fatbin" in sections, f"missing CUDA kernels in {backend}")


def launch_settings(args: argparse.Namespace) -> dict:
    port = loopback_port(args.base_url)
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]*", args.model) is not None,
            "supply a nonempty model ID without spaces")
    require(12288 <= args.context <= 65536, "use 12288..65536 total tokens for this profile")
    fitq = args.format == "fitq"
    require(fitq or (not args.host_embed and args.drafter is None), "host embeddings and drafting require FITQ")
    host = fitq if args.host_embed is None else args.host_embed
    budget = args.max_vram or ("11g" if fitq else "max")
    require(re.fullmatch(r"max|[1-9][0-9]*[mg]", budget) is not None, "use a VRAM budget like 11g, 12000m or max")
    binary = (args.bin_dir or args.lightning / "target/release").resolve() / "hdlab-serve"
    profile = args.lightning.resolve() / "configs" / PROFILES[args.format][0]
    folder = str(args.checkpoint.resolve())
    draft = str(args.drafter.resolve()) if args.drafter else None
    require(draft != folder, "use a separate paired drafter")
    argv = [
        str(binary), "--profile", str(profile), "--checkpoint", folder,
        "--model", args.model, "--listen", f"127.0.0.1:{port}", "--slots", "1", "--replicas", "1",
        "--context", str(args.context), "--max-model-len", str(args.context),
        "--max-vram", budget, "--kv-format", KV_FORMAT,
        "--host-embed" if host else "--no-host-embed",
        *(["--drafter", draft] if draft else ["--no-draft"]),
        "--no-vision", "--prefix-cache", "off", "--no-vram-state-offload",
        "--default-reasoning-effort", "off", "--worker-timeout", "3600",
    ]
    return {
        "argv": argv, "model": args.model, "checkpoint": folder, "format": args.format,
        "base_url": args.base_url, "context": args.context, "slots": 1, "max_vram": budget,
        "kv_format": KV_FORMAT, "host_embed": host, "layer_offload": False, "drafter": draft,
        "memory_test": "uncapped" if budget == "max" else "simulation",
        "lightning_revision": LIGHTNING_REVISION, "renderer_sha256": RENDERER_SHA256,
        "template_sha256": TEMPLATE_SHA256, "tokenizer_sha256": TOKENIZER_SHA256,
    }


def launch(args: argparse.Namespace) -> None:
    settings = launch_settings(args)
    check_destination(args.output, args.checkpoint, args.drafter)
    scope = memory_scope()
    argv = settings["argv"]
    folder = Path(settings["checkpoint"])
    binary = Path(argv[0])
    backend_dir = (args.backend_dir or args.lightning / "build/cuda").resolve()
    backend = backend_dir / "libhdlab_backend.so"
    env = {key: value for key, value in os.environ.items() if not key.startswith("HDLAB_")}
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(backend_dir), env.get("LD_LIBRARY_PATH"))))
    gpu = env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    require(re.fullmatch(r"[0-9]+|GPU-[0-9A-Fa-f-]+", gpu) is not None, "select exactly one CUDA_VISIBLE_DEVICES GPU")
    check_revision(args.lightning, LIGHTNING_REVISION)
    require(sha256(Path(argv[2])) == PROFILES[args.format][1], "unexpected Lightning profile")
    require(sha256(args.lightning / "crates/hdlab-serve/src/request.rs") == RENDERER_SHA256,
            "unexpected Lightning chat renderer")
    check_backend(binary, backend, env)
    check_tokenizer(folder)
    require(json.loads((folder / "config.json").read_bytes())["model_type"] == "muse_glimmer",
            "expected a Muse Glimmer checkpoint")
    require(not (folder / "model.fitq").exists(), "unexpected legacy FITQ checkpoint")
    if args.format == "bf16":
        require(not (folder / "fitq_manifest.json").exists(), "BF16 directory contains a FITQ manifest")
        weights, draft = check_bf16(folder), None
    else:
        weights, draft = check_fitq(folder, args.drafter.resolve() if args.drafter else None)
    settings.update(pid=os.getpid(), gpu=gpu, memory_scope=str(scope), weights_sha256=weights,
                    drafter_sha256=draft, binary_sha256=sha256(binary), backend_sha256=sha256(backend))
    with socket.socket() as test:
        test.bind(("127.0.0.1", loopback_port(args.base_url)))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)
    print(f"Starting {args.model} from {folder} on {args.base_url} ({settings['memory_test']})", flush=True)
    os.execve(binary, argv, env)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Serve one local Muse checkpoint under tools/run_under_memcap.sh.")
    cli.add_argument("--lightning", required=True, type=Path, help="pinned Lightning checkout")
    cli.add_argument("--bin-dir", type=Path, help="directory with hdlab-serve (default LIGHTNING/target/release)")
    cli.add_argument("--backend-dir", type=Path, help="directory with the CUDA library (default LIGHTNING/build/cuda)")
    cli.add_argument("--format", required=True, choices=["bf16", "fitq"])
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--model", required=True, help="exact served model ID")
    cli.add_argument("--base-url", default="http://127.0.0.1:8080")
    cli.add_argument("--context", type=int, default=65536, help="total KV and request cap, 12288..65536")
    cli.add_argument("--max-vram", help="11g simulation for FITQ, max for BF16 by default")
    cli.add_argument("--host-embed", action=argparse.BooleanOptionalAction, help="default on for FITQ only")
    cli.add_argument("--drafter", type=Path, help="verified paired FITQ assistant, default off")
    cli.add_argument("--output", type=Path, required=True, help="fresh launch JSON path")
    return cli


def main() -> int:
    args = parser().parse_args()
    try:
        launch(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError,
            ImportError, subprocess.CalledProcessError) as error:
        print(f"Cannot serve Muse: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
