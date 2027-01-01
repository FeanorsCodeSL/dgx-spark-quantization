from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from holo4_common import fp4q_rows_gpu, fp8_quantize_gpu, load_jsonl, prepare_record_inputs


def collect_ref_logprobs(
    model: Qwen3_5ForConditionalGeneration,
    encoded: list[tuple[dict, dict[str, torch.Tensor], torch.Tensor]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    refs = []
    with torch.inference_mode():
        for rec, enc, mask in encoded:
            enc_gpu = {k: v.to("cuda:0") for k, v in enc.items()}
            logits = model(**enc_gpu, use_cache=False).logits[0, :-1].to(torch.float32)
            pos_mask = mask[1:]
            if not pos_mask.any():
                pos_mask = torch.ones_like(pos_mask)
            sel = logits[pos_mask]
            lp = F.log_softmax(sel, dim=-1)
            topk_lp, topk_id = torch.topk(lp, k=256, dim=-1)
            p_top = topk_lp.exp().sum(dim=-1)
            leftover = (1.0 - p_top).clamp(min=1e-12)
            refs.append((topk_id.cpu(), topk_lp.cpu(), leftover.cpu(), pos_mask))
            del enc_gpu, logits, sel, lp
    return refs


def eval_kld_against_ref(
    model: Qwen3_5ForConditionalGeneration,
    encoded: list[tuple[dict, dict[str, torch.Tensor], torch.Tensor]],
    refs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    by_dom: dict[str, list[float]] = {"all": [], "screenshots": [], "window_controls": [], "general_text": []}
    top1_hits = 0
    top1_tot = 0
    with torch.inference_mode():
        for (rec, enc, _), (topk_id, topk_lp, leftover_p, pos_mask) in zip(encoded, refs):
            enc_gpu = {k: v.to("cuda:0") for k, v in enc.items()}
            logits = model(**enc_gpu, use_cache=False).logits[0, :-1][pos_mask].to(torch.float32)
            lp = F.log_softmax(logits, dim=-1)
            tid = topk_id.to("cuda:0")
            ref_lp = topk_lp.to("cuda:0")
            ref_p = ref_lp.exp()
            ref_rem = leftover_p.to("cuda:0")
            cand_lp = torch.gather(lp, -1, tid)
            cand_rem = (1.0 - cand_lp.exp().sum(dim=-1)).clamp(min=1e-12)
            kld_pos = (ref_p * (ref_lp - cand_lp)).sum(dim=-1) + ref_rem * (ref_rem.log() - cand_rem.log())
            kld_pos = kld_pos.clamp(min=0.0)
            vals = kld_pos.cpu().tolist()
            by_dom["all"].extend(vals)
            if rec["domain"] in by_dom:
                by_dom[rec["domain"]].extend(vals)
            top1_hits += int((logits.argmax(dim=-1) == tid[:, 0]).sum().item())
            top1_tot += int(tid.shape[0])
            del enc_gpu, logits, lp
    return {
        "kld_all": sum(by_dom["all"]) / max(1, len(by_dom["all"])),
        "kld_vision": sum(by_dom["screenshots"]) / max(1, len(by_dom["screenshots"])),
        "kld_controls": sum(by_dom["window_controls"]) / max(1, len(by_dom["window_controls"])),
        "kld_text": sum(by_dom["general_text"]) / max(1, len(by_dom["general_text"])),
        "top1": top1_hits / max(1, top1_tot),
        "n_pos": top1_tot,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--layer-start", type=int, required=True)
    ap.add_argument("--layer-end", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(str(args.model))
    records = load_jsonl(args.probe)
    encoded = []
    for rec in records:
        enc, mask = prepare_record_inputs(proc, rec, max_text_tokens=1024, max_image_side=1024)
        encoded.append((rec, enc, mask))
    print(f"Prepared {len(encoded)} probe sequences ({sum(int(m.sum()) for _, _, m in encoded)} assistant positions)")

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_kernels=False,
    ).to("cuda:0")
    model.eval()
    refs = collect_ref_logprobs(model, encoded)
    print(f"BF16 reference captured in {time.time() - t0:.1f}s")

    layers = model.model.language_model.layers
    results = []
    for li in range(args.layer_start, args.layer_end + 1):
        tl = time.time()
        layer = layers[li]
        kind = layer.block_type

        mlp = layer.mlp
        orig_mlp = {
            "gate": mlp.gate_proj.weight.data.clone(),
            "up": mlp.up_proj.weight.data.clone(),
            "down": mlp.down_proj.weight.data.clone(),
        }
        for name, mod in [("gate", mlp.gate_proj), ("up", mlp.up_proj), ("down", mlp.down_proj)]:
            _, _, _, recon = fp4q_rows_gpu(orig_mlp[name].to(torch.float32))
            mod.weight.data.copy_(recon.to(torch.bfloat16))
        m_nvfp4 = eval_kld_against_ref(model, encoded, refs)

        for name, mod in [("gate", mlp.gate_proj), ("up", mlp.up_proj), ("down", mlp.down_proj)]:
            _, _, recon = fp8_quantize_gpu(orig_mlp[name].to(torch.float32), mode="amax")
            mod.weight.data.copy_(recon.to(torch.bfloat16))
        m_fp8 = eval_kld_against_ref(model, encoded, refs)

        for name, mod in [("gate", mlp.gate_proj), ("up", mlp.up_proj), ("down", mlp.down_proj)]:
            mod.weight.data.copy_(orig_mlp[name])
        del orig_mlp

        attn_cmp = None
        if li in (0, 1, 62, 63) or li % 8 == 0 or kind == "full_attention":
            if kind == "linear_attention":
                mods = [("qkv", layer.linear_attn.in_proj_qkv), ("z", layer.linear_attn.in_proj_z), ("out", layer.linear_attn.out_proj)]
            else:
                mods = [("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj), ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj)]
            orig_a = {n: mod.weight.data.clone() for n, mod in mods}
            for n, mod in mods:
                _, _, recon = fp8_quantize_gpu(orig_a[n].to(torch.float32), mode="amax")
                mod.weight.data.copy_(recon.to(torch.bfloat16))
            a_amax = eval_kld_against_ref(model, encoded, refs)
            for n, mod in mods:
                _, _, recon = fp8_quantize_gpu(orig_a[n].to(torch.float32), mode="mse")
                mod.weight.data.copy_(recon.to(torch.bfloat16))
            a_mse = eval_kld_against_ref(model, encoded, refs)
            for n, mod in mods:
                mod.weight.data.copy_(orig_a[n])
            del orig_a
            attn_cmp = {"amax_kld": a_amax["kld_all"], "mse_kld": a_mse["kld_all"]}

        row = {
            "layer": li,
            "kind": kind,
            "mlp_nvfp4": m_nvfp4,
            "mlp_fp8_amax": m_fp8,
            "mlp_fp8_gain_all": m_nvfp4["kld_all"] - m_fp8["kld_all"],
            "mlp_fp8_gain_vision": m_nvfp4["kld_vision"] - m_fp8["kld_vision"],
            "attn_fp8_cmp": attn_cmp,
            "elapsed_s": round(time.time() - tl, 2),
        }
        results.append(row)
        print(
            f"L{li:02d} ({kind[:4]}) nvfp4={m_nvfp4['kld_all']:.6f} (vis={m_nvfp4['kld_vision']:.6f}) "
            f"fp8={m_fp8['kld_all']:.6f} gain={row['mlp_fp8_gain_all']:.6f} ({row['elapsed_s']}s)",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"layer_start": args.layer_start, "layer_end": args.layer_end, "results": results}, indent=2), encoding="utf-8")
    print(f"SENSITIVITY_DONE {args.layer_start}..{args.layer_end} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
