from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from holo4_common import (
    fp4q_gptq_gpu,
    fp4q_rows_gpu,
    fp8_quantize_gpu,
    load_jsonl,
    prepare_record_inputs,
)


class _StopAfterCapture(Exception):
    pass


def capture_layer0_inputs(
    model: Qwen3_5ForConditionalGeneration,
    proc,
    records: list[dict],
    max_text_tokens: int,
    max_image_side: int,
) -> list[dict]:
    device = torch.device("cuda:0")
    model.model.visual.to(device)
    model.model.language_model.embed_tokens.to(device)
    model.model.language_model.rotary_emb.to(device)

    captured: dict = {}

    def pre_hook(_mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        pe = kwargs.get("position_embeddings")
        pids = kwargs.get("position_ids")
        captured["hidden"] = h.detach().to("cpu", dtype=torch.bfloat16)
        captured["cos"] = pe[0].detach().to("cpu", dtype=torch.bfloat16)
        captured["sin"] = pe[1].detach().to("cpu", dtype=torch.bfloat16)
        captured["position_ids"] = pids.detach().to("cpu") if pids is not None else None
        raise _StopAfterCapture()

    handle = model.model.language_model.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    items = []
    tot_tokens = 0
    with torch.inference_mode():
        for rec in records:
            enc, _ = prepare_record_inputs(proc, rec, max_text_tokens=max_text_tokens, max_image_side=max_image_side)
            enc_gpu = {k: v.to(device) for k, v in enc.items()}
            captured.clear()
            try:
                model(**enc_gpu, use_cache=False)
            except _StopAfterCapture:
                pass
            assert "hidden" in captured, f"Failed to capture layer 0 input for {rec['id']}"
            tot_tokens += int(captured["hidden"].shape[1])
            items.append({
                "id": rec["id"],
                "domain": rec["domain"],
                "hidden": captured["hidden"],
                "cos": captured["cos"],
                "sin": captured["sin"],
                "position_ids": captured["position_ids"],
            })
            del enc_gpu
    handle.remove()
    model.model.visual.to("cpu")
    model.model.language_model.embed_tokens.to("cpu")
    model.model.language_model.rotary_emb.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Captured {len(items)} calibration sequences ({tot_tokens:,} total tokens)", flush=True)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fp8-mlp-layers", type=str, default="", help="Comma-separated layer indices to keep in FP8")
    ap.add_argument("--attn-fp8-mode", choices=("amax", "mse", "gptq"), default="mse")
    ap.add_argument("--mlp-fp8-mode", choices=("amax", "mse", "gptq"), default="mse")
    ap.add_argument("--mlp-nvfp4-mode", choices=("gptq", "rtn"), default="gptq")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--max-text-tokens", type=int, default=1536)
    ap.add_argument("--max-image-side", type=int, default=1280)
    args = ap.parse_args()

    t0 = time.time()
    fp8_mlp_set = {int(x) for x in args.fp8_mlp_layers.split(",") if x.strip()}
    print(
        f"Starting Holo4-27B quantization: fp8_mlp={sorted(fp8_mlp_set)} ({len(fp8_mlp_set)} layers), "
        f"attn={args.attn_fp8_mode}, mlp_fp8={args.mlp_fp8_mode}, mlp_nvfp4={args.mlp_nvfp4_mode}, damp={args.damp}",
        flush=True,
    )

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    proc = AutoProcessor.from_pretrained(str(args.model))
    records = load_jsonl(args.calib)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    model.eval()

    items = capture_layer0_inputs(model, proc, records, args.max_text_tokens, args.max_image_side)
    n_layers = len(model.model.language_model.layers)
    total_shards = n_layers + 2
    weight_map: dict[str, str] = {}
    total_bytes = 0
    layer_stats: list[dict] = []

    for li in range(n_layers):
        tl = time.time()
        layer = model.model.language_model.layers[li].to(device)
        kind = layer.block_type
        prefix = f"model.language_model.layers.{li}."
        shard_name = f"model-{li + 1:05d}-of-{total_shards:05d}.safetensors"
        shard_tensors: dict[str, torch.Tensor] = {}

        if kind == "linear_attention":
            attn_projs = [
                ("linear_attn.in_proj_qkv", layer.linear_attn.in_proj_qkv),
                ("linear_attn.in_proj_z", layer.linear_attn.in_proj_z),
                ("linear_attn.out_proj", layer.linear_attn.out_proj),
            ]
        else:
            attn_projs = [
                ("self_attn.q_proj", layer.self_attn.q_proj),
                ("self_attn.k_proj", layer.self_attn.k_proj),
                ("self_attn.v_proj", layer.self_attn.v_proj),
                ("self_attn.o_proj", layer.self_attn.o_proj),
            ]

        diag_acc: dict[str, torch.Tensor] = {}
        hess_acc: dict[str, torch.Tensor] = {}
        hooks = []
        need_attn_stats = args.attn_fp8_mode != "amax"
        need_attn_h = args.attn_fp8_mode == "gptq"

        if need_attn_stats:
            def make_hook(name: str, in_dim: int):
                diag_acc[name] = torch.zeros(in_dim, dtype=torch.float64, device=device)
                if need_attn_h:
                    hess_acc[name] = torch.zeros((in_dim, in_dim), dtype=torch.float64, device=device)

                def _hk(_mod, inp):
                    x = inp[0].detach().reshape(-1, in_dim).to(torch.float32)
                    diag_acc[name] += (x * x).sum(dim=0, dtype=torch.float64)
                    if need_attn_h:
                        hess_acc[name] += (x.T @ x).to(torch.float64)
                return _hk

            for pname, mod in attn_projs:
                hooks.append(mod.register_forward_pre_hook(make_hook(pname, mod.in_features)))

            with torch.inference_mode():
                for it in items:
                    h = it["hidden"].to(device)
                    pe = (it["cos"].to(device), it["sin"].to(device))
                    pids = it["position_ids"].to(device) if it["position_ids"] is not None else None
                    hn = layer.input_layernorm(h)
                    if kind == "linear_attention":
                        _ = layer.linear_attn(hidden_states=hn, cache=None, attention_mask=None)
                    else:
                        _ = layer.self_attn(hidden_states=hn, attention_mask=None, position_ids=pids, cache=None, position_embeddings=pe)
                    del h, pe, pids, hn

            for hk in hooks:
                hk.remove()

        attn_rel_errs = {}
        for pname, mod in attn_projs:
            w_f32 = mod.weight.data.to(torch.float32)
            cw = None
            if pname in diag_acc:
                cw = diag_acc[pname].to(torch.float32)
                cw = cw / cw.mean().clamp(min=1e-12)
            q_fp8, s_fp8, recon = fp8_quantize_gpu(
                w_f32,
                col_weight=cw,
                mode=args.attn_fp8_mode,
                hessian_f64=hess_acc.get(pname),
                damp=args.damp,
            )
            rel_err = float(((w_f32 - recon).norm() / w_f32.norm().clamp(min=1e-12)).item())
            attn_rel_errs[pname] = round(rel_err, 5)
            u = q_fp8.view(torch.uint8)
            assert not ((u & 0x7F) == 0x7F).any().item(), f"NaN E4M3 in {prefix}{pname}"
            shard_tensors[f"{prefix}{pname}.weight"] = q_fp8.cpu()
            shard_tensors[f"{prefix}{pname}.weight_scale"] = torch.tensor(s_fp8, dtype=torch.float32)
            mod.weight.data.copy_(recon.to(torch.bfloat16))
            del w_f32, recon
        diag_acc.clear()
        hess_acc.clear()

        h_dim = layer.mlp.gate_proj.in_features
        ff_dim = layer.mlp.down_proj.in_features
        mlp_is_fp8 = li in fp8_mlp_set
        need_full_h_mlp = (not mlp_is_fp8 and args.mlp_nvfp4_mode == "gptq") or (mlp_is_fp8 and args.mlp_fp8_mode == "gptq")
        need_diag_mlp = (not mlp_is_fp8) or (mlp_is_fp8 and args.mlp_fp8_mode != "amax")
        H_gu = torch.zeros((h_dim, h_dim), dtype=torch.float64, device=device) if need_full_h_mlp else None
        diag_gu = torch.zeros(h_dim, dtype=torch.float64, device=device) if (need_diag_mlp and H_gu is None) else None

        with torch.inference_mode():
            for it in items:
                h = it["hidden"].to(device)
                pe = (it["cos"].to(device), it["sin"].to(device))
                pids = it["position_ids"].to(device) if it["position_ids"] is not None else None
                hn = layer.input_layernorm(h)
                if kind == "linear_attention":
                    ao = layer.linear_attn(hidden_states=hn, cache=None, attention_mask=None)
                else:
                    ao, _ = layer.self_attn(hidden_states=hn, attention_mask=None, position_ids=pids, cache=None, position_embeddings=pe)
                res_post_attn = h + ao
                it["hidden"] = res_post_attn.to("cpu", dtype=torch.bfloat16)
                if H_gu is not None or diag_gu is not None:
                    mlp_in = layer.post_attention_layernorm(res_post_attn).reshape(-1, h_dim).to(torch.float32)
                    if H_gu is not None:
                        H_gu += (mlp_in.T @ mlp_in).to(torch.float64)
                    else:
                        assert diag_gu is not None
                        diag_gu += (mlp_in * mlp_in).sum(dim=0, dtype=torch.float64)
                    del mlp_in
                del h, pe, pids, hn, ao, res_post_attn

        mlp_rel_errs = {}
        for pname, mod in [("mlp.gate_proj", layer.mlp.gate_proj), ("mlp.up_proj", layer.mlp.up_proj)]:
            w_f32 = mod.weight.data.to(torch.float32)
            if mlp_is_fp8:
                cw = None
                if H_gu is not None:
                    cw = torch.diagonal(H_gu).clamp(min=1e-12).to(torch.float32)
                elif diag_gu is not None:
                    cw = diag_gu.clamp(min=1e-12).to(torch.float32)
                if cw is not None:
                    cw = cw / cw.mean().clamp(min=1e-12)
                q_fp8, s_fp8, recon = fp8_quantize_gpu(
                    w_f32, col_weight=cw, mode=args.mlp_fp8_mode, hessian_f64=H_gu, damp=args.damp
                )
                u = q_fp8.view(torch.uint8)
                assert not ((u & 0x7F) == 0x7F).any().item()
                shard_tensors[f"{prefix}{pname}.weight"] = q_fp8.cpu()
                shard_tensors[f"{prefix}{pname}.weight_scale"] = torch.tensor(s_fp8, dtype=torch.float32)
            else:
                if args.mlp_nvfp4_mode == "gptq":
                    assert H_gu is not None
                    packed, sc_fp8, gs, recon = fp4q_gptq_gpu(w_f32, H_gu, damp=args.damp, block=128)
                else:
                    assert diag_gu is not None
                    cw = diag_gu.clamp(min=1e-12).to(torch.float32)
                    packed, sc_fp8, gs, recon = fp4q_rows_gpu(w_f32, col_weight=cw)
                su = sc_fp8.view(torch.uint8)
                assert not ((su & 0x80) != 0).any().item() and not (su == 0x7F).any().item()
                shard_tensors[f"{prefix}{pname}.weight"] = packed.cpu()
                shard_tensors[f"{prefix}{pname}.weight_scale"] = sc_fp8.cpu()
                shard_tensors[f"{prefix}{pname}.weight_scale_2"] = torch.tensor(gs, dtype=torch.float32)
            rel_err = float(((w_f32 - recon).norm() / w_f32.norm().clamp(min=1e-12)).item())
            mlp_rel_errs[pname] = round(rel_err, 5)
            mod.weight.data.copy_(recon.to(torch.bfloat16))
            del w_f32, recon
        del H_gu, diag_gu
        torch.cuda.empty_cache()

        H_down = torch.zeros((ff_dim, ff_dim), dtype=torch.float64, device=device) if need_full_h_mlp else None
        diag_down = torch.zeros(ff_dim, dtype=torch.float64, device=device) if (need_diag_mlp and H_down is None) else None
        if H_down is not None or diag_down is not None:
            with torch.inference_mode():
                for it in items:
                    res_pa = it["hidden"].to(device)
                    mlp_in = layer.post_attention_layernorm(res_pa)
                    act = (F.silu(layer.mlp.gate_proj(mlp_in)) * layer.mlp.up_proj(mlp_in)).reshape(-1, ff_dim).to(torch.float32)
                    if H_down is not None:
                        H_down += (act.T @ act).to(torch.float64)
                    else:
                        assert diag_down is not None
                        diag_down += (act * act).sum(dim=0, dtype=torch.float64)
                    del res_pa, mlp_in, act

        pname, mod = "mlp.down_proj", layer.mlp.down_proj
        w_f32 = mod.weight.data.to(torch.float32)
        if mlp_is_fp8:
            cw = None
            if H_down is not None:
                cw = torch.diagonal(H_down).clamp(min=1e-12).to(torch.float32)
            elif diag_down is not None:
                cw = diag_down.clamp(min=1e-12).to(torch.float32)
            if cw is not None:
                cw = cw / cw.mean().clamp(min=1e-12)
            q_fp8, s_fp8, recon = fp8_quantize_gpu(
                w_f32, col_weight=cw, mode=args.mlp_fp8_mode, hessian_f64=H_down, damp=args.damp
            )
            u = q_fp8.view(torch.uint8)
            assert not ((u & 0x7F) == 0x7F).any().item()
            shard_tensors[f"{prefix}{pname}.weight"] = q_fp8.cpu()
            shard_tensors[f"{prefix}{pname}.weight_scale"] = torch.tensor(s_fp8, dtype=torch.float32)
        else:
            if args.mlp_nvfp4_mode == "gptq":
                assert H_down is not None
                packed, sc_fp8, gs, recon = fp4q_gptq_gpu(w_f32, H_down, damp=args.damp, block=128)
            else:
                assert diag_down is not None
                cw = diag_down.clamp(min=1e-12).to(torch.float32)
                packed, sc_fp8, gs, recon = fp4q_rows_gpu(w_f32, col_weight=cw)
            su = sc_fp8.view(torch.uint8)
            assert not ((su & 0x80) != 0).any().item() and not (su == 0x7F).any().item()
            shard_tensors[f"{prefix}{pname}.weight"] = packed.cpu()
            shard_tensors[f"{prefix}{pname}.weight_scale"] = sc_fp8.cpu()
            shard_tensors[f"{prefix}{pname}.weight_scale_2"] = torch.tensor(gs, dtype=torch.float32)
        mlp_rel_errs[pname] = round(float(((w_f32 - recon).norm() / w_f32.norm().clamp(min=1e-12)).item()), 5)
        mod.weight.data.copy_(recon.to(torch.bfloat16))
        del w_f32, recon, H_down, diag_down
        torch.cuda.empty_cache()

        with torch.inference_mode():
            for it in items:
                res_pa = it["hidden"].to(device)
                mlp_in = layer.post_attention_layernorm(res_pa)
                mlp_out = layer.mlp(mlp_in)
                it["hidden"] = (res_pa + mlp_out).to("cpu", dtype=torch.bfloat16)
                del res_pa, mlp_in, mlp_out

        already = set(shard_tensors.keys())
        for k, v in layer.state_dict().items():
            full_k = prefix + k
            if full_k in already:
                continue
            shard_tensors[full_k] = v.detach().to("cpu", dtype=torch.bfloat16).contiguous()

        save_file(shard_tensors, str(out_dir / shard_name))
        for k, v in shard_tensors.items():
            weight_map[k] = shard_name
            total_bytes += v.numel() * v.element_size()

        model.model.language_model.layers[li] = torch.nn.Identity()
        del layer, shard_tensors
        gc.collect()
        torch.cuda.empty_cache()

        row = {
            "layer": li,
            "kind": kind,
            "mlp_fmt": "F8_E4M3" if mlp_is_fp8 else "NVFP4",
            "attn_rel_errs": attn_rel_errs,
            "mlp_rel_errs": mlp_rel_errs,
            "elapsed_s": round(time.time() - tl, 2),
        }
        layer_stats.append(row)
        print(
            f"L{li:02d}/{n_layers-1} [{row['mlp_fmt']:7s}] mlp_err={mlp_rel_errs} ({row['elapsed_s']}s)",
            flush=True,
        )

    g_shard = f"model-{n_layers + 1:05d}-of-{total_shards:05d}.safetensors"
    g_tensors = {
        "model.language_model.embed_tokens.weight": model.model.language_model.embed_tokens.weight.detach().to("cpu", dtype=torch.bfloat16).contiguous(),
        "model.language_model.norm.weight": model.model.language_model.norm.weight.detach().to("cpu", dtype=torch.bfloat16).contiguous(),
        "lm_head.weight": model.lm_head.weight.detach().to("cpu", dtype=torch.bfloat16).contiguous(),
    }
    save_file(g_tensors, str(out_dir / g_shard))
    for k, v in g_tensors.items():
        weight_map[k] = g_shard
        total_bytes += v.numel() * v.element_size()
    del g_tensors

    v_shard = f"model-{n_layers + 2:05d}-of-{total_shards:05d}.safetensors"
    v_tensors = {f"model.visual.{k}": v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in model.model.visual.state_dict().items()}
    save_file(v_tensors, str(out_dir / v_shard))
    for k, v in v_tensors.items():
        weight_map[k] = v_shard
        total_bytes += v.numel() * v.element_size()
    del v_tensors

    index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")

    for fn in [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        "README.md",
    ]:
        src = args.model / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)

    manifest = {
        "source_model": str(args.model),
        "calib_file": str(args.calib),
        "fp8_mlp_layers": sorted(fp8_mlp_set),
        "nvfp4_mlp_layers": [i for i in range(n_layers) if i not in fp8_mlp_set],
        "attn_fp8_mode": args.attn_fp8_mode,
        "mlp_fp8_mode": args.mlp_fp8_mode,
        "mlp_nvfp4_mode": args.mlp_nvfp4_mode,
        "damp": args.damp,
        "total_bytes": total_bytes,
        "tensor_count": len(weight_map),
        "elapsed_s": round(time.time() - t0, 2),
        "layers": layer_stats,
    }
    (out_dir / "quant_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"QUANT_DONE {out_dir}: {total_bytes / 1e9:.2f} GB, {len(weight_map)} tensors in {manifest['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
