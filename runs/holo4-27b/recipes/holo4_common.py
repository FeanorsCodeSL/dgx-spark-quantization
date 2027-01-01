from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

E2M1_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
FP4Q_OFFSETS = list(sorted(range(-8, 17), key=abs))


def build_e4m3_lut_cpu() -> torch.Tensor:
    u = torch.arange(256, dtype=torch.uint8)
    f = u.view(torch.float8_e4m3fn).to(torch.float32)
    f[0x7F] = float("nan")
    f[0xFF] = float("nan")
    return f


_LUT_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def get_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _LUT_CACHE:
        e4m3 = build_e4m3_lut_cpu().to(device)
        ue4m3 = e4m3[:127].contiguous()
        e2m1 = torch.tensor(E2M1_VALS, dtype=torch.float32, device=device)
        _LUT_CACHE[key] = (e4m3, ue4m3, e2m1)
    return _LUT_CACHE[key]


_OFFSETS_CACHE: dict[str, torch.Tensor] = {}


def get_offsets(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _OFFSETS_CACHE:
        _OFFSETS_CACHE[key] = torch.tensor(FP4Q_OFFSETS, dtype=torch.int32, device=device)
    return _OFFSETS_CACHE[key]


def e2m1_round_gpu(x: torch.Tensor) -> torch.Tensor:
    a = x.abs()
    c = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    neg = (x < 0) & (c > 0)
    return c | (neg.to(torch.uint8) << 3)


def e2m1_mag_round_gpu(a: torch.Tensor) -> torch.Tensor:
    qv = torch.where(a > 0.25, 0.5, 0.0)
    qv = torch.where(a >= 0.75, 1.0, qv)
    qv = torch.where(a > 1.25, 1.5, qv)
    qv = torch.where(a >= 1.75, 2.0, qv)
    qv = torch.where(a > 2.5, 3.0, qv)
    qv = torch.where(a >= 3.5, 4.0, qv)
    qv = torch.where(a > 5.0, 6.0, qv)
    return qv


def ue4m3_round_gpu(x: torch.Tensor) -> torch.Tensor:
    clamped = x.clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn)
    u = clamped.view(torch.uint8)
    return u.clamp(max=126)


def e4m3_round_gpu(x: torch.Tensor) -> torch.Tensor:
    clamped = x.clamp(min=-448.0, max=448.0).to(torch.float8_e4m3fn)
    u = clamped.view(torch.uint8)
    u = torch.where((u & 0x7F) == 0x7F, (u & 0x80) | 0x7E, u)
    return u.view(torch.float8_e4m3fn)


def pick_ue4m3_scales_block_gpu(
    g16: torch.Tensor,
    gs: float,
    col_w16: torch.Tensor | None = None,
) -> torch.Tensor:
    _, ue4m3, _ = get_luts(g16.device)
    offs = get_offsets(g16.device)
    ag = g16.abs()
    amax = ag.amax(dim=-1)
    c0 = ue4m3_round_gpu(amax / (6.0 * gs)).to(torch.int32)
    c = (c0.unsqueeze(1) + offs.unsqueeze(0)).clamp(0, 126)
    sd_lut = ue4m3 * gs
    inv_lut = torch.where(sd_lut > 0, 1.0 / torch.where(sd_lut > 0, sd_lut, torch.ones_like(sd_lut)), torch.zeros_like(sd_lut))

    sd = sd_lut[c].unsqueeze(-1)
    inv = inv_lut[c].unsqueeze(-1)
    ag3 = ag.unsqueeze(1)
    qv = e2m1_mag_round_gpu(ag3 * inv)
    diff = qv * sd - ag3
    e2 = diff * diff
    if col_w16 is not None:
        e2 = e2 * col_w16.view(1, 1, 16)
    err = e2.sum(dim=-1)
    best_idx = err.argmin(dim=1)
    best_code = c.gather(1, best_idx.unsqueeze(1)).squeeze(1)
    return best_code.to(torch.uint8)


def fp4q_rows_gpu(
    w_f32: torch.Tensor,
    gs: float | None = None,
    col_weight: torch.Tensor | None = None,
    chunk_rows: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    rows, K = w_f32.shape
    assert K % 16 == 0
    G = K // 16
    _, ue4m3, e2m1 = get_luts(w_f32.device)
    if gs is None:
        amax = float(w_f32.abs().max().item())
        gs = float(np.float32(amax) / np.float32(6.0 * 448.0)) if amax > 0 else 1.0
    gs = float(np.float32(gs))
    sd_lut = ue4m3 * gs
    inv_lut = torch.where(sd_lut > 0, 1.0 / torch.where(sd_lut > 0, sd_lut, torch.ones_like(sd_lut)), torch.zeros_like(sd_lut))

    packed = torch.empty((rows, K // 2), dtype=torch.uint8, device=w_f32.device)
    scales = torch.empty((rows, G), dtype=torch.uint8, device=w_f32.device)
    recon = torch.empty_like(w_f32)
    cw = col_weight.view(1, G, 16) if col_weight is not None else None

    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        nr = r1 - r0
        gc = w_f32[r0:r1].reshape(nr, G, 16)
        ag = gc.abs()
        amax_g = ag.amax(dim=-1)
        c0 = ue4m3_round_gpu(amax_g / (6.0 * gs)).to(torch.int32)
        best_err = None
        best_code = None
        for d in FP4Q_OFFSETS:
            c = (c0 + d).clamp(0, 126)
            sd = sd_lut[c].unsqueeze(-1)
            inv = inv_lut[c].unsqueeze(-1)
            qv = e2m1_mag_round_gpu(ag * inv)
            diff = qv * sd - ag
            e2 = diff * diff
            if cw is not None:
                e2 = e2 * cw
            err = e2.sum(dim=-1)
            if best_err is None:
                best_err = err
                best_code = c
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_code = torch.where(better, c, best_code)
        assert best_code is not None
        sc = best_code.to(torch.uint8)
        scales[r0:r1] = sc
        sd = sd_lut[best_code].unsqueeze(-1)
        inv = inv_lut[best_code].unsqueeze(-1)
        q = e2m1_round_gpu(gc * inv).reshape(nr, K)
        packed[r0:r1] = q[:, 0::2] | (q[:, 1::2] << 4)
        recon[r0:r1] = (e2m1[q.long()].reshape(nr, G, 16) * sd).reshape(nr, K)

    return packed, scales.view(torch.float8_e4m3fn), gs, recon


def fp4q_gptq_gpu(
    w_f32: torch.Tensor,
    hessian_f64: torch.Tensor,
    damp: float = 0.01,
    block: int = 128,
    gs: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    device = w_f32.device
    rows, K = w_f32.shape
    assert K % 16 == 0
    _, ue4m3, e2m1 = get_luts(device)
    if gs is None:
        amax = float(w_f32.abs().max().item())
        gs = float(np.float32(amax) / np.float32(6.0 * 448.0)) if amax > 0 else 1.0
    gs = float(np.float32(gs))

    h = hessian_f64.to(device=device, dtype=torch.float64).clone()
    diag_h = torch.diagonal(h)
    pos_mask = diag_h > 0
    mean_diag = float(diag_h[pos_mask].mean().item()) if pos_mask.any() else 1.0
    if not math.isfinite(mean_diag) or mean_diag <= 0:
        mean_diag = 1.0
    dead = ~pos_mask
    if dead.any():
        h[dead, dead] = mean_diag

    hinv = None
    eye_k = torch.eye(K, dtype=torch.float64, device=device)
    for try_damp in (damp, max(damp * 5, 0.05), 0.1, 0.25):
        hd = h + (try_damp * mean_diag) * eye_k
        try:
            L = torch.linalg.cholesky(hd)
            h_inv = torch.cholesky_inverse(L)
            hinv = torch.linalg.cholesky(h_inv, upper=True).to(torch.float32)
            dg = torch.diagonal(hd).to(torch.float32)
            break
        except RuntimeError:
            continue
    if hinv is None:
        return fp4q_rows_gpu(w_f32, gs=gs, col_weight=torch.diagonal(h).clamp(min=1e-12).to(torch.float32))

    del h, eye_k
    w = w_f32.clone()
    codes = torch.empty((rows, K), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, K // 16), dtype=torch.uint8, device=device)
    recon = torch.empty((rows, K), dtype=torch.float32, device=device)

    sd = None
    inv = None
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        cnt = i2 - i1
        w1 = w[:, i1:i2].clone()
        e1 = torch.zeros((rows, cnt), dtype=torch.float32, device=device)
        hi = hinv[i1:i2, i1:i2]
        for i in range(cnt):
            c = i1 + i
            if c % 16 == 0:
                sc = pick_ue4m3_scales_block_gpu(w1[:, i : i + 16], gs, dg[c : c + 16])
                scales[:, c // 16] = sc
                sd = ue4m3[sc.long()] * gs
                inv = torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, torch.ones_like(sd)), torch.zeros_like(sd))
            col = w1[:, i]
            q = e2m1_round_gpu(col * inv)
            codes[:, c] = q
            q_val = e2m1[q.long()] * sd
            recon[:, c] = q_val
            d_ii = hi[i, i]
            err = (col - q_val) / d_ii
            if i + 1 < cnt:
                w1[:, i + 1 :] -= err.unsqueeze(1) * hi[i, i + 1 :].unsqueeze(0)
            e1[:, i] = err
        if i2 < K:
            w[:, i2:] -= e1 @ hinv[i1:i2, i2:]

    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, scales.view(torch.float8_e4m3fn), gs, recon


def fp8_quantize_gpu(
    w_f32: torch.Tensor,
    col_weight: torch.Tensor | None = None,
    mode: str = "mse",
    hessian_f64: torch.Tensor | None = None,
    damp: float = 0.01,
    block: int = 128,
) -> tuple[torch.Tensor, float, torch.Tensor]:
    device = w_f32.device
    amax = float(w_f32.abs().max().item())
    s_max = float(np.float32(amax) / np.float32(448.0)) if amax > 0 else 1.0

    if mode == "amax" or amax == 0:
        s_best = s_max
    else:
        cw = col_weight.view(1, -1) if col_weight is not None else None
        best_err = float("inf")
        s_best = s_max
        alphas = [1.0 - 0.02 * k for k in range(36)]
        for a in alphas:
            s = float(np.float32(s_max * a))
            if s <= 0:
                continue
            q = e4m3_round_gpu(w_f32 / s).to(torch.float32) * s
            diff = w_f32 - q
            e2 = diff * diff
            if cw is not None:
                e2 = e2 * cw
            err = float(e2.sum().item())
            if err < best_err:
                best_err = err
                s_best = s
        a_win = s_best / s_max
        for delta in (-0.015, -0.010, -0.005, 0.005, 0.010, 0.015):
            a = min(1.0, max(0.28, a_win + delta))
            s = float(np.float32(s_max * a))
            q = e4m3_round_gpu(w_f32 / s).to(torch.float32) * s
            diff = w_f32 - q
            e2 = diff * diff
            if cw is not None:
                e2 = e2 * cw
            err = float(e2.sum().item())
            if err < best_err:
                best_err = err
                s_best = s

    if mode == "gptq" and hessian_f64 is not None:
        rows, K = w_f32.shape
        h = hessian_f64.to(device=device, dtype=torch.float64).clone()
        diag_h = torch.diagonal(h)
        pos_mask = diag_h > 0
        mean_diag = float(diag_h[pos_mask].mean().item()) if pos_mask.any() else 1.0
        dead = ~pos_mask
        if dead.any():
            h[dead, dead] = mean_diag
        eye_k = torch.eye(K, dtype=torch.float64, device=device)
        hinv = None
        for try_damp in (damp, max(damp * 5, 0.05), 0.1):
            try:
                L = torch.linalg.cholesky(h + (try_damp * mean_diag) * eye_k)
                hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).to(torch.float32)
                break
            except RuntimeError:
                continue
        if hinv is not None:
            w = w_f32.clone()
            q_codes = torch.empty((rows, K), dtype=torch.float8_e4m3fn, device=device)
            recon = torch.empty((rows, K), dtype=torch.float32, device=device)
            inv_s = 1.0 / s_best
            for i1 in range(0, K, block):
                i2 = min(i1 + block, K)
                cnt = i2 - i1
                w1 = w[:, i1:i2].clone()
                e1 = torch.zeros((rows, cnt), dtype=torch.float32, device=device)
                hi = hinv[i1:i2, i1:i2]
                for i in range(cnt):
                    c = i1 + i
                    col = w1[:, i]
                    qc = e4m3_round_gpu(col * inv_s)
                    q_codes[:, c] = qc
                    qv = qc.to(torch.float32) * s_best
                    recon[:, c] = qv
                    err = (col - qv) / hi[i, i]
                    if i + 1 < cnt:
                        w1[:, i + 1 :] -= err.unsqueeze(1) * hi[i, i + 1 :].unsqueeze(0)
                    e1[:, i] = err
                if i2 < K:
                    w[:, i2:] -= e1 @ hinv[i1:i2, i2:]
            return q_codes, s_best, recon

    q_codes = e4m3_round_gpu(w_f32 / s_best)
    recon = q_codes.to(torch.float32) * s_best
    return q_codes, s_best, recon


def prepare_record_inputs(
    proc: Any,
    rec: dict,
    max_text_tokens: int = 1536,
    max_image_side: int = 1280,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    images: list[Image.Image] = []
    clean_msgs = []
    for m in rec["messages"]:
        nm = dict(m)
        if isinstance(nm.get("content"), list):
            parts = []
            for p in nm["content"]:
                if p.get("type") == "image":
                    img = Image.open(p["image"]).convert("RGB")
                    if max(img.size) > max_image_side:
                        ratio = max_image_side / max(img.size)
                        img = img.resize((max(28, int(img.width * ratio)), max(28, int(img.height * ratio))), Image.LANCZOS)
                    images.append(img)
                    parts.append({"type": "image"})
                else:
                    parts.append(p)
            nm["content"] = parts
        if nm.get("tool_calls"):
            new_tcs = []
            for tc in nm["tool_calls"]:
                ntc = dict(tc)
                fn = dict(ntc.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
                ntc["function"] = fn
                new_tcs.append(ntc)
            nm["tool_calls"] = new_tcs
        clean_msgs.append(nm)

    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if rec.get("tools"):
        kwargs["tools"] = rec["tools"]
    text = proc.apply_chat_template(clean_msgs, **kwargs)
    if images:
        enc = proc(text=[text], images=images, return_tensors="pt")
    else:
        enc = proc(text=[text], return_tensors="pt")

    seq_len = int(enc["input_ids"].shape[1])
    if not images and seq_len > max_text_tokens:
        for k in list(enc.keys()):
            if isinstance(enc[k], torch.Tensor) and enc[k].ndim >= 2 and enc[k].shape[1] == seq_len:
                enc[k] = enc[k][:, :max_text_tokens].contiguous()
        seq_len = max_text_tokens

    ids = enc["input_ids"][0].tolist()
    tok = proc.tokenizer
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    asst_id = tok.encode("assistant", add_special_tokens=False)[0]
    mask = torch.zeros(seq_len, dtype=torch.bool)
    in_asst = False
    i = 0
    while i < seq_len:
        if ids[i] == im_start and i + 1 < seq_len and ids[i + 1] == asst_id:
            in_asst = True
            i += 2
            if i < seq_len and tok.decode([ids[i]]) == "\n":
                i += 1
            continue
        if in_asst:
            mask[i] = True
            if ids[i] == im_end:
                in_asst = False
        i += 1
    if not mask.any():
        mask[max(1, seq_len // 4) :] = True
    return dict(enc), mask


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
