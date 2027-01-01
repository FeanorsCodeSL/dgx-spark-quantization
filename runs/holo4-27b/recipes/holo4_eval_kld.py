from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from holo4_common import e4m3_round_gpu, get_luts, load_jsonl, prepare_record_inputs


def dequantize_into_model(model: Qwen3_5ForConditionalGeneration, quant_dir: Path, round_head_fp8: bool = True) -> dict:
    device = torch.device("cuda:0")
    _, ue4m3, e2m1 = get_luts(device)
    idx = json.loads((quant_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    shards: dict[str, list[str]] = {}
    for k, s in wmap.items():
        shards.setdefault(s, []).append(k)

    handles = {s: safe_open(str(quant_dir / s), framework="pt", device="cpu") for s in shards}
    params = dict(model.named_parameters())
    counts = {"nvfp4": 0, "fp8": 0, "head_fp8_rows": 0, "bf16": 0}

    for pname, param in params.items():
        base = pname[:-len(".weight")] if pname.endswith(".weight") else None
        packed_k = (base + ".weight_packed") if base else None

        if packed_k and packed_k in wmap:
            codes = handles[wmap[packed_k]].get_tensor(packed_k).to(device)
            sc = handles[wmap[base + ".weight_scale"]].get_tensor(base + ".weight_scale").view(torch.uint8).to(device)
            gs_k = base + ".weight_global_scale"
            gs_val = float(handles[wmap[gs_k]].get_tensor(gs_k).reshape(-1)[0].item())
            gs = 1.0 / gs_val
            rows, half_k = codes.shape
            K = half_k * 2
            q = torch.empty((rows, K), dtype=torch.long, device=device)
            q[:, 0::2] = (codes & 0x0F).long()
            q[:, 1::2] = ((codes >> 4) & 0x0F).long()
            w = (e2m1[q].reshape(rows, K // 16, 16) * (ue4m3[sc.long()] * gs).unsqueeze(-1)).reshape(rows, K)
            param.data.copy_(w.to(torch.bfloat16))
            counts["nvfp4"] += 1
            del codes, sc, q, w
        elif pname in wmap:
            t = handles[wmap[pname]].get_tensor(pname)
            if t.dtype == torch.uint8 and base and (base + ".weight_scale_2") in wmap:
                codes = t.to(device)
                sc = handles[wmap[base + ".weight_scale"]].get_tensor(base + ".weight_scale").view(torch.uint8).to(device)
                gs = float(handles[wmap[base + ".weight_scale_2"]].get_tensor(base + ".weight_scale_2").reshape(-1)[0].item())
                rows, half_k = codes.shape
                K = half_k * 2
                q = torch.empty((rows, K), dtype=torch.long, device=device)
                q[:, 0::2] = (codes & 0x0F).long()
                q[:, 1::2] = ((codes >> 4) & 0x0F).long()
                w = (e2m1[q].reshape(rows, K // 16, 16) * (ue4m3[sc.long()] * gs).unsqueeze(-1)).reshape(rows, K)
                param.data.copy_(w.to(torch.bfloat16))
                counts["nvfp4"] += 1
                del codes, sc, q, w
            elif t.dtype == torch.float8_e4m3fn:
                s_k = base + ".weight_scale"
                s_t = handles[wmap[s_k]].get_tensor(s_k).to(device=device, dtype=torch.float32)
                w = t.to(device=device, dtype=torch.float32) * s_t
                param.data.copy_(w.to(torch.bfloat16))
                counts["fp8"] += 1
                del w, s_t
            else:
                if pname == "lm_head.weight" and round_head_fp8:
                    w = t.to(device=device, dtype=torch.float32)
                    row_max = w.abs().amax(dim=-1, keepdim=True)
                    rs = torch.where(row_max > 0, row_max / 448.0, torch.ones_like(row_max))
                    w_q = e4m3_round_gpu(w / rs).to(torch.float32) * rs
                    param.data.copy_(w_q.to(torch.bfloat16))
                    counts["head_fp8_rows"] += 1
                    del w, row_max, rs, w_q
                else:
                    param.data.copy_(t.to(device=device, dtype=torch.bfloat16))
                    counts["bf16"] += 1
            del t

    handles.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return counts


def build_reference(model_dir: Path, eval_path: Path, out_dir: Path, topk: int = 256, max_text_tokens: int = 3072) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(str(model_dir))
    records = load_jsonl(eval_path)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False).to("cuda:0")
    model.eval()

    meta_rows = []
    tensors = {}
    with torch.inference_mode():
        for i, rec in enumerate(records):
            enc, mask = prepare_record_inputs(proc, rec, max_text_tokens=max_text_tokens, max_image_side=1280)
            seq_len = int(enc["input_ids"].shape[1])
            is_fallback = bool(mask[max(1, seq_len // 4):].all().item() and not mask[:max(1, seq_len // 4)].any().item())
            enc_gpu = {k: v.to("cuda:0") for k, v in enc.items()}
            logits = model(**enc_gpu, use_cache=False).logits[0, :-1].to(torch.float32)
            targets = enc["input_ids"][0, 1:]
            pos_mask = mask[1:]
            if not pos_mask.any():
                pos_mask = torch.ones_like(pos_mask)
            sel = logits[pos_mask]
            tgt = targets[pos_mask].to(torch.int32)
            lp = F.log_softmax(sel, dim=-1)
            tk_lp, tk_id = torch.topk(lp, k=topk, dim=-1)
            tgt_lp = torch.gather(lp, -1, tgt.to("cuda:0", dtype=torch.long).unsqueeze(-1)).squeeze(-1)
            leftover = (1.0 - tk_lp.exp().sum(dim=-1)).clamp(min=1e-12)
            tensors[f"c{i}.topk_id"] = tk_id.to("cpu", dtype=torch.int32)
            tensors[f"c{i}.topk_lp"] = tk_lp.to("cpu", dtype=torch.float32)
            tensors[f"c{i}.leftover"] = leftover.to("cpu", dtype=torch.float32)
            tensors[f"c{i}.target_id"] = tgt.cpu()
            tensors[f"c{i}.target_lp"] = tgt_lp.to("cpu", dtype=torch.float32)
            meta_rows.append({
                "idx": i,
                "id": rec["id"],
                "domain": rec["domain"],
                "lang": rec.get("lang"),
                "seq_len": seq_len,
                "n_pos": int(pos_mask.sum().item()),
                "has_asst_turn": not is_fallback,
            })
            del enc_gpu, logits, sel, lp
            if (i + 1) % 10 == 0 or i + 1 == len(records):
                print(f"REF {i+1}/{len(records)} ({time.time()-t0:.1f}s)", flush=True)

    save_file(tensors, str(out_dir / "bf16_ref.safetensors"))
    (out_dir / "bf16_ref_meta.json").write_text(json.dumps({
        "model": str(model_dir),
        "eval_path": str(eval_path),
        "topk": topk,
        "max_text_tokens": max_text_tokens,
        "elapsed_s": round(time.time() - t0, 2),
        "records": meta_rows,
    }, indent=2), encoding="utf-8")
    print(f"REF_DONE {len(records)} records in {time.time()-t0:.1f}s", flush=True)


def bootstrap_ci(conv_metrics: list[tuple[float, float, float, int]], n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    arr = np.array(conv_metrics, dtype=np.float64)
    n = len(arr)
    tot_pos = arr[:, 3].sum()
    mean_kld = float(arr[:, 0].sum() / tot_pos)
    mean_top1 = float(arr[:, 1].sum() / tot_pos)
    ppl_ratio = float(math.exp(arr[:, 2].sum() / tot_pos))
    if n < 2:
        return {"mean_kld": mean_kld, "top1": mean_top1, "ppl_ratio": ppl_ratio, "n_conv": n, "n_pos": int(tot_pos)}
    idx = rng.integers(0, n, size=(n_boot, n))
    s = arr[idx].sum(axis=1)
    klds = s[:, 0] / s[:, 3]
    top1s = s[:, 1] / s[:, 3]
    ppls = np.exp(s[:, 2] / s[:, 3])
    return {
        "mean_kld": round(mean_kld, 6),
        "kld_ci95": [round(float(np.percentile(klds, 2.5)), 6), round(float(np.percentile(klds, 97.5)), 6)],
        "top1_pct": round(mean_top1 * 100.0, 3),
        "top1_ci95": [round(float(np.percentile(top1s, 2.5)) * 100.0, 3), round(float(np.percentile(top1s, 97.5)) * 100.0, 3)],
        "ppl_ratio": round(ppl_ratio, 6),
        "ppl_ratio_ci95": [round(float(np.percentile(ppls, 2.5)), 6), round(float(np.percentile(ppls, 97.5)), 6)],
        "n_conv": n,
        "n_pos": int(tot_pos),
    }


def score_candidate(base_model_dir: Path, quant_dir: Path, eval_path: Path, ref_dir: Path, out_path: Path, round_head_fp8: bool = True) -> None:
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(str(base_model_dir))
    records = load_jsonl(eval_path)
    ref_meta = json.loads((ref_dir / "bf16_ref_meta.json").read_text(encoding="utf-8"))
    max_text_tokens = int(ref_meta.get("max_text_tokens", 1536))
    ref_handle = safe_open(str(ref_dir / "bf16_ref.safetensors"), framework="pt", device="cpu")

    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(base_model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False).to("cuda:0")
    model.eval()
    deq_counts = dequantize_into_model(model, quant_dir, round_head_fp8=round_head_fp8)
    print("DEQUANT_LOADED", deq_counts, flush=True)

    per_conv = []
    all_pos_klds = []
    asst_pos_klds = []
    with torch.inference_mode():
        for i, rec in enumerate(records):
            enc, mask = prepare_record_inputs(proc, rec, max_text_tokens=max_text_tokens, max_image_side=1280)
            seq_len = int(enc["input_ids"].shape[1])
            has_asst = bool(ref_meta["records"][i].get("has_asst_turn", not (mask[max(1, seq_len // 4):].all().item() and not mask[:max(1, seq_len // 4)].any().item())))
            enc_gpu = {k: v.to("cuda:0") for k, v in enc.items()}
            logits = model(**enc_gpu, use_cache=False).logits[0, :-1].to(torch.float32)
            pos_mask = mask[1:]
            if not pos_mask.any():
                pos_mask = torch.ones_like(pos_mask)
            sel = logits[pos_mask]
            lp = F.log_softmax(sel, dim=-1)

            tk_id = ref_handle.get_tensor(f"c{i}.topk_id").to("cuda:0", dtype=torch.long)
            tk_lp = ref_handle.get_tensor(f"c{i}.topk_lp").to("cuda:0")
            ref_rem = ref_handle.get_tensor(f"c{i}.leftover").to("cuda:0")
            tgt_id = ref_handle.get_tensor(f"c{i}.target_id").to("cuda:0", dtype=torch.long)
            ref_tgt_lp = ref_handle.get_tensor(f"c{i}.target_lp").to("cuda:0")

            cand_lp = torch.gather(lp, -1, tk_id)
            cand_rem = (1.0 - cand_lp.exp().sum(dim=-1)).clamp(min=1e-12)
            kld_pos = ((tk_lp.exp() * (tk_lp - cand_lp)).sum(dim=-1) + ref_rem * (ref_rem.log() - cand_rem.log())).clamp(min=0.0)
            top1_ok = (sel.argmax(dim=-1) == tk_id[:, 0]).to(torch.float32)
            cand_tgt_lp = torch.gather(lp, -1, tgt_id.unsqueeze(-1)).squeeze(-1)
            nll_diff = (-cand_tgt_lp) - (-ref_tgt_lp)

            n_pos = int(tk_id.shape[0])
            per_conv.append({
                "idx": i,
                "id": rec["id"],
                "domain": rec["domain"],
                "lang": rec.get("lang"),
                "n_pos": n_pos,
                "has_asst_turn": has_asst,
                "sum_kld": float(kld_pos.sum().item()),
                "mean_kld": float(kld_pos.mean().item()),
                "sum_top1": float(top1_ok.sum().item()),
                "top1": float(top1_ok.mean().item()),
                "sum_nll_diff": float(nll_diff.sum().item()),
            })
            klist = kld_pos.cpu().tolist()
            all_pos_klds.extend(klist)
            if has_asst:
                asst_pos_klds.extend(klist)
            del enc_gpu, logits, sel, lp

    def agg(rows):
        return bootstrap_ci([(r["sum_kld"], r["sum_top1"], r["sum_nll_diff"], r["n_pos"]) for r in rows])

    kld_arr = np.array(all_pos_klds, dtype=np.float64)
    asst_rows = [r for r in per_conv if r["has_asst_turn"]]
    asst_arr = np.array(asst_pos_klds, dtype=np.float64) if asst_pos_klds else kld_arr
    summary = {
        "quant_dir": str(quant_dir),
        "dequant_counts": deq_counts,
        "round_head_fp8": round_head_fp8,
        "max_text_tokens": max_text_tokens,
        "all": agg(per_conv),
        "assistant_only": agg(asst_rows) if asst_rows else None,
        "percentiles": {
            "median": round(float(np.percentile(kld_arr, 50)), 6),
            "p90": round(float(np.percentile(kld_arr, 90)), 6),
            "p99": round(float(np.percentile(kld_arr, 99)), 6),
        },
        "assistant_percentiles": {
            "median": round(float(np.percentile(asst_arr, 50)), 6),
            "p90": round(float(np.percentile(asst_arr, 90)), 6),
            "p99": round(float(np.percentile(asst_arr, 99)), 6),
        },
        "by_domain": {
            dom: agg([r for r in per_conv if r["domain"] == dom])
            for dom in sorted({r["domain"] for r in per_conv})
        },
        "by_domain_assistant_only": {
            dom: agg([r for r in asst_rows if r["domain"] == dom])
            for dom in sorted({r["domain"] for r in asst_rows})
        },
        "per_conv": per_conv,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SCORE_DONE", json.dumps({"assistant_only": summary["assistant_only"], "by_domain_assistant_only": summary["by_domain_assistant_only"], "all": summary["all"]}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ref = sub.add_parser("ref")
    p_ref.add_argument("--model", type=Path, required=True)
    p_ref.add_argument("--eval", type=Path, required=True)
    p_ref.add_argument("--out", type=Path, required=True)
    p_ref.add_argument("--max-text-tokens", type=int, default=3072)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--base-model", type=Path, required=True)
    p_sc.add_argument("--quant-dir", type=Path, required=True)
    p_sc.add_argument("--eval", type=Path, required=True)
    p_sc.add_argument("--ref", type=Path, required=True)
    p_sc.add_argument("--out", type=Path, required=True)
    p_sc.add_argument("--no-head-fp8", action="store_true")

    args = ap.parse_args()
    if args.cmd == "ref":
        build_reference(args.model, args.eval, args.out, max_text_tokens=args.max_text_tokens)
    else:
        score_candidate(args.base_model, args.quant_dir, args.eval, args.ref, args.out, round_head_fp8=not args.no_head_fp8)


if __name__ == "__main__":
    main()
