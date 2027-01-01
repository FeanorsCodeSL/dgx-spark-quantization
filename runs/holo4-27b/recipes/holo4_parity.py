from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from holo4_common import load_jsonl, prepare_record_inputs


def check_checkpoint_integrity(model_dir: Path) -> dict:
    idx_path = model_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = idx["weight_map"]
    shards = sorted(set(weight_map.values()))
    total_payload = 0
    dtypes: dict[str, int] = {}
    shard_meta = {}
    for sname in shards:
        sp = model_dir / sname
        if not sp.is_file():
            raise FileNotFoundError(sp)
        with sp.open("rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(hlen))
        header.pop("__metadata__", None)
        expected_keys = {k for k, v in weight_map.items() if v == sname}
        if set(header.keys()) != expected_keys:
            raise ValueError(f"Header mismatch in {sname}")
        off = 0
        for t in sorted(header.values(), key=lambda x: x["data_offsets"]):
            st, en = t["data_offsets"]
            dt = t["dtype"]
            dtypes[dt] = dtypes.get(dt, 0) + 1
            bpe = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}[dt]
            if st != off or en - st != math.prod(t["shape"]) * bpe:
                raise ValueError(f"Invalid tensor layout in {sname}")
            off = en
        if 8 + hlen + off != sp.stat().st_size:
            raise ValueError(f"Shard size mismatch in {sname}")
        total_payload += off
        shard_meta[sname] = sp.stat().st_size
    cfg_sha = hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest()
    tok_sha = hashlib.sha256((model_dir / "tokenizer.json").read_bytes()).hexdigest()
    return {
        "tensor_count": len(weight_map),
        "shard_count": len(shards),
        "total_payload_bytes": total_payload,
        "dtypes": dtypes,
        "config_sha256": cfg_sha,
        "tokenizer_sha256": tok_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    integrity = check_checkpoint_integrity(args.model)
    print("INTEGRITY_OK", json.dumps(integrity))

    proc = AutoProcessor.from_pretrained(str(args.model))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_kernels=False,
    ).to("cuda:0")
    model.eval()

    records = load_jsonl(args.probe)
    picked = []
    for dom in ("screenshots", "window_controls", "general_text"):
        for r in records:
            if r["domain"] == dom:
                picked.append(r)
                if sum(1 for x in picked if x["domain"] == dom) >= (2 if dom == "screenshots" else 1):
                    break

    checks = []
    with torch.inference_mode():
        for rec in picked:
            enc, mask = prepare_record_inputs(proc, rec, max_text_tokens=1024, max_image_side=1280)
            enc_gpu = {k: v.to("cuda:0") for k, v in enc.items()}
            out = model(**enc_gpu, use_cache=False)
            logits = out.logits[0, -1].to(torch.float32)
            assert torch.isfinite(logits).all(), f"Non-finite logits on {rec['id']}"
            top5 = torch.topk(logits, 5)
            sha = hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest()
            checks.append({
                "id": rec["id"],
                "domain": rec["domain"],
                "seq_len": int(enc["input_ids"].shape[1]),
                "has_image": "pixel_values" in enc,
                "assistant_tokens": int(mask.sum().item()),
                "top1_id": int(top5.indices[0].item()),
                "top1_tok": proc.tokenizer.decode([int(top5.indices[0].item())]),
                "top5_ids": [int(x) for x in top5.indices.tolist()],
                "last_logit_sha256": sha,
            })
            del enc_gpu, out, logits

    report = {
        "model": str(args.model),
        "integrity": integrity,
        "forward_checks": checks,
        "elapsed_s": round(time.time() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PARITY_OK", json.dumps({"elapsed_s": report["elapsed_s"], "checks": len(checks)}))


if __name__ == "__main__":
    main()
