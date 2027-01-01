from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    sz = path.stat().st_size
    chunk = 64 << 20
    with path.open("rb") as f:
        h.update(f.read(min(chunk, sz)))
        if sz > chunk:
            f.seek(max(0, sz - chunk))
            h.update(f.read(chunk))
    h.update(str(sz).encode())
    return h.hexdigest()


class Job:
    def __init__(self, writer):
        self.w = writer
        self.t0 = time.time()
        self.rows = []

    def _report(self, name: str, size: int, dt: float) -> None:
        self.rows.append((name, size, dt))
        print(f"  {name:32s} {size / (1 << 20):8.1f} MiB ({dt:.1f}s)", flush=True)

    def file(self, name: str, path: Path) -> None:
        t = time.time()
        self.w.add_file(name, str(path))
        self._report(name, path.stat().st_size, time.time() - t)

    def bytes(self, name: str, data: bytes) -> None:
        t = time.time()
        self.w.add_bytes(name, data)
        self._report(name, len(data), time.time() - t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt-repo", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    conv_dir = args.basalt_repo / "tools" / "convert"
    tools_dir = args.basalt_repo / "tools"
    sys.path.insert(0, str(conv_dir))
    sys.path.insert(0, str(tools_dir))

    import checkpoint_qwen35 as cq
    import model_file as mf
    import model_sections as S

    orig_layer = dict(cq.LAYER)

    class MixedHolo4Plan(cq.Plan):
        def __init__(self, ck, head=None):
            has_mtp = any(k.startswith("mtp.") for k in ck.t)
            saved_mtp = ck.text.get("mtp_num_hidden_layers")
            if not has_mtp:
                ck.text["mtp_num_hidden_layers"] = 0
                self.GLOBALS = {k: v for k, v in cq.GLOBAL.items() if not k.startswith("mtp.")}
            else:
                self.GLOBALS = dict(cq.GLOBAL)
            self.RULES = dict(orig_layer)
            for mk in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                gname, _form, how = self.RULES[mk]
                self.RULES[mk] = (gname, "Q8", how)
            try:
                super().__init__(ck, head=head)
            finally:
                if not has_mtp and saved_mtp is not None:
                    ck.text["mtp_num_hidden_layers"] = saved_mtp

        def make_kv(self, name):
            has_mtp = any(k.startswith("mtp.") for k in self.ck.t)
            saved_mtp = self.ck.text.get("mtp_num_hidden_layers")
            if not has_mtp:
                self.ck.text["mtp_num_hidden_layers"] = 0
            try:
                return super().make_kv(name)
            finally:
                if not has_mtp and saved_mtp is not None:
                    self.ck.text["mtp_num_hidden_layers"] = saved_mtp

    def die(msg: str) -> None:
        raise SystemExit(f"PACK_ERROR: {msg}")

    args.head = None
    cq.build(args, Job, fingerprint, die, plan_cls=MixedHolo4Plan)

    print("Verifying section SHA-256 hashes...", flush=True)
    bad = mf.verify_all(str(args.out), workers=args.workers)
    if bad:
        die(f"Hash verification failed for sections: {bad}")

    m = mf.ModelFile(str(args.out))
    meta = json.loads(m.read("meta"))
    from collections import Counter
    tc = Counter(v["type"] for v in meta["tensors"].values())
    mlp_types = Counter(v["type"] for k, v in meta["tensors"].items() if ".ffn_" in k and k.endswith(".weight"))
    print("PACK_VERIFIED", json.dumps({
        "file": str(args.out),
        "bytes": m.total_bytes,
        "gib": round(m.total_bytes / (1 << 30), 3),
        "sections": m.names(),
        "tensor_types": dict(tc),
        "mlp_weight_types": dict(mlp_types),
        "has_dflash": "dflash" in meta,
        "has_vision": "vision/mmproj" in m.sections,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
