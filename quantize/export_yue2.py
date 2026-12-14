#!/usr/bin/env python3
"""Offline exporter for YuE2-3B + Oobleck 1D VAE (High-Precision & Max-Speed).

Produces:
  - yue2_ar_w8a16.safetensors (profile=hp) OR yue2_ar_u4a16.safetensors (profile=ms)
    * Pre-fused AR qkv_proj [4096, 2048] and gate_up_proj [12288, 2048] per layer 0..27
    * hp: per-row symmetric INT8 (*.weight I8 + *.scale F32)
    * ms: asymmetric UINT4 group_size=32 (*.qweight U8 + *.scales F16 + *.mins F16)
    * model.embed_tokens.weight and RMSNorm weights kept in BF16
  - yue2_nar_bf16.safetensors
    * Pre-fused NAR nar_self_attn.qkv_proj [4096, 2048] and nar_mlp.gate_up_proj [12288, 2048]
    * All NAR layer weights + vae2llm + llm2vae + time_embedder + latent_pos_embed.pe in BF16
  - yue2_vae_fp16.safetensors (decoder-only)
    * Pre-folded weight_norm (dim=0: w = g * v / ||v||_dim12) in FP64 -> FP16
    * Biases and SnakeBeta (alpha, beta) kept in F32 (52.76 dB SNR vs FP32 golden)
  - Copies qwen.tiktoken, config.json, yue2_generation_config.json, vae_config.json
  - Writes halo_manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP_SIZE = 32


def quantize_per_row_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.to(torch.float32)
    scale = wf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def quantize_u4_g32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    if cols % GROUP_SIZE != 0:
        raise ValueError(f"cols={cols} not divisible by {GROUP_SIZE}")
    n_groups = cols // GROUP_SIZE
    wf = w.to(torch.float32).reshape(rows, n_groups, GROUP_SIZE)
    mn = wf.amin(dim=-1)
    mx = wf.amax(dim=-1)
    sc = ((mx - mn) / 15.0).clamp(min=1e-8)
    mn_h = mn.to(torch.float16)
    sc_h = sc.to(torch.float16)
    q = torch.round((wf - mn_h.float().unsqueeze(-1)) / sc_h.float().unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    q = q.reshape(rows, cols // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, sc_h.contiguous(), mn_h.contiguous()


def fold_weight_norm_dim0(weight_g: torch.Tensor, weight_v: torch.Tensor) -> torch.Tensor:
    g = weight_g.to(torch.float64)
    v = weight_v.to(torch.float64)
    v_norm = torch.linalg.norm(v.reshape(v.shape[0], -1), dim=1).clamp(min=1e-12)
    v_norm = v_norm.reshape([v.shape[0]] + [1] * (v.ndim - 1))
    return (g * (v / v_norm)).to(torch.float16).contiguous()


def export_yue2_ar_nar(yue2_dir: Path, out_dir: Path, profile: str, reuse_from: Path | None) -> tuple[dict, dict]:
    st_path = yue2_dir / "model.safetensors"
    ar_raw: Dict[str, torch.Tensor] = {}
    nar_raw: Dict[str, torch.Tensor] = {}
    need_nar = reuse_from is None or not (reuse_from / "yue2_nar_bf16.safetensors").is_file()

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            is_nar = (
                ".nar_" in k
                or k.startswith(("vae2llm.", "llm2vae.", "time_embedder.", "latent_pos_embed."))
            )
            if is_nar:
                if need_nar:
                    nar_raw[k] = f.get_tensor(k)
            else:
                ar_raw[k] = f.get_tensor(k)

    # Pre-fuse AR qkv_proj and gate_up_proj for all 28 layers
    n_layers = 28
    for i in range(n_layers):
        p = f"model.layers.{i}"
        q = ar_raw.pop(f"{p}.self_attn.q_proj.weight")
        k = ar_raw.pop(f"{p}.self_attn.k_proj.weight")
        v = ar_raw.pop(f"{p}.self_attn.v_proj.weight")
        ar_raw[f"{p}.self_attn.qkv_proj.weight"] = torch.cat([q, k, v], dim=0).contiguous()

        g = ar_raw.pop(f"{p}.mlp.gate_proj.weight")
        u = ar_raw.pop(f"{p}.mlp.up_proj.weight")
        ar_raw[f"{p}.mlp.gate_up_proj.weight"] = torch.cat([g, u], dim=0).contiguous()

    # Quantize AR linears
    ar_out: Dict[str, torch.Tensor] = {}
    ar_quant_count = 0
    for k, t in ar_raw.items():
        is_linear = (
            t.ndim == 2
            and k.endswith(".weight")
            and k != "model.embed_tokens.weight"
        )
        if is_linear:
            base = k[:-len(".weight")]
            if profile == "hp":
                qw, sc = quantize_per_row_int8(t)
                ar_out[k] = qw
                ar_out[f"{base}.scale"] = sc
            else:
                qw, sc, mn = quantize_u4_g32(t)
                ar_out[f"{base}.qweight"] = qw
                ar_out[f"{base}.scales"] = sc
                ar_out[f"{base}.mins"] = mn
            ar_quant_count += 1
        else:
            ar_out[k] = t.to(torch.bfloat16).contiguous()

    ar_fname = "yue2_ar_w8a16.safetensors" if profile == "hp" else "yue2_ar_u4a16.safetensors"
    ar_path = out_dir / ar_fname
    save_file(ar_out, str(ar_path))
    ar_info = {
        "file": ar_fname,
        "tensors": len(ar_out),
        "quantized_linears": ar_quant_count,
        "bytes": ar_path.stat().st_size,
    }

    nar_path = out_dir / "yue2_nar_bf16.safetensors"
    if not need_nar and reuse_from is not None:
        src = reuse_from / "yue2_nar_bf16.safetensors"
        shutil.copy2(src, nar_path)
        nar_info = {"file": "yue2_nar_bf16.safetensors", "reused_from": str(src), "bytes": nar_path.stat().st_size}
    else:
        for i in range(n_layers):
            p = f"model.layers.{i}"
            q = nar_raw.pop(f"{p}.nar_self_attn.q_proj.weight")
            k = nar_raw.pop(f"{p}.nar_self_attn.k_proj.weight")
            v = nar_raw.pop(f"{p}.nar_self_attn.v_proj.weight")
            nar_raw[f"{p}.nar_self_attn.qkv_proj.weight"] = torch.cat([q, k, v], dim=0).contiguous()

            g = nar_raw.pop(f"{p}.nar_mlp.gate_proj.weight")
            u = nar_raw.pop(f"{p}.nar_mlp.up_proj.weight")
            nar_raw[f"{p}.nar_mlp.gate_up_proj.weight"] = torch.cat([g, u], dim=0).contiguous()

        nar_out = {k: v.to(torch.bfloat16).contiguous() for k, v in nar_raw.items()}
        save_file(nar_out, str(nar_path))
        nar_info = {"file": "yue2_nar_bf16.safetensors", "tensors": len(nar_out), "bytes": nar_path.stat().st_size}

    return ar_info, nar_info


def export_yue2_vae(vae_dir: Path, out_dir: Path, reuse_from: Path | None) -> dict:
    vae_out_path = out_dir / "yue2_vae_fp16.safetensors"
    if reuse_from is not None and (reuse_from / "yue2_vae_fp16.safetensors").is_file():
        src = reuse_from / "yue2_vae_fp16.safetensors"
        shutil.copy2(src, vae_out_path)
        return {"file": "yue2_vae_fp16.safetensors", "reused_from": str(src), "bytes": vae_out_path.stat().st_size}

    raw: Dict[str, torch.Tensor] = {}
    with safe_open(str(vae_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("decoder."):
                raw[k] = f.get_tensor(k)

    out: Dict[str, torch.Tensor] = {}
    folded = 0
    for k in sorted(list(raw.keys())):
        if k.endswith(".weight_g"):
            prefix = k[:-len(".weight_g")]
            g = raw[k]
            v = raw[f"{prefix}.weight_v"]
            out[f"{prefix}.weight"] = fold_weight_norm_dim0(g, v)
            folded += 1
        elif k.endswith(".weight_v"):
            continue
        else:
            # Keep biases, SnakeBeta alpha/beta in F32
            out[k] = raw[k].to(torch.float32).contiguous()

    save_file(out, str(vae_out_path))
    return {"file": "yue2_vae_fp16.safetensors", "tensors": len(out), "folded_convs": folded, "bytes": vae_out_path.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yue2-dir", type=Path, required=True)
    ap.add_argument("--vae-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--profile", choices=["hp", "ms"], required=True)
    ap.add_argument("--reuse-nar-vae-from", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ar_info, nar_info = export_yue2_ar_nar(args.yue2_dir, args.output_dir, args.profile, args.reuse_nar_vae_from)
    vae_info = export_yue2_vae(args.vae_dir, args.output_dir, args.reuse_nar_vae_from)

    for fname in ("qwen.tiktoken", "config.json", "yue2_generation_config.json"):
        src = args.yue2_dir / fname
        if src.is_file():
            shutil.copy2(src, args.output_dir / fname)
    vae_cfg = args.vae_dir / "config.json"
    if vae_cfg.is_file():
        shutil.copy2(vae_cfg, args.output_dir / "vae_config.json")

    manifest = {
        "schema_version": 1,
        "model_family": "yue2",
        "profile": f"yue2-{args.profile}",
        "default_nar_steps": 16 if args.profile == "hp" else 8,
        "ar": ar_info,
        "nar": nar_info,
        "vae": vae_info,
        "export_seconds": round(time.perf_counter() - t0, 2),
    }
    (args.output_dir / "halo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
