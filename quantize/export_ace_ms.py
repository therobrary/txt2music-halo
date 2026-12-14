#!/usr/bin/env python3
"""Export ACE Music V1 Flash weights to the Halo Max-Speed layout."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from export_ace_hp import FUSE_GROUPS, _cast, _copy_metadata, _fuse, _read, _save, _torch

GROUP_SIZE = 32
PROFILE_MANIFEST = {
    "profile": "ace-ms",
    "lm_quantization": "asymmetric_u4_g32",
    "dit_default_steps": 8,
}
LM_LINEAR_SUFFIXES = (
    ".in_proj_qkvzba.weight", ".out_proj.weight", ".qkv_proj.weight",
    ".o_proj.weight", ".gate_up_proj.weight", ".down_proj.weight",
)


def _pack_u4(q: Any) -> Any:
    """Pack adjacent quantized values into low/high nibbles."""
    torch, _, _ = _torch()
    if q.ndim != 3 or q.shape[-1] != GROUP_SIZE:
        raise ValueError(f"expected [rows, groups, {GROUP_SIZE}] uint4 values, got {tuple(q.shape)}")
    if q.dtype != torch.uint8:
        q = q.to(torch.uint8)
    paired = q.reshape(*q.shape[:-1], GROUP_SIZE // 2, 2)
    return ((paired[..., 0] & 0x0F) | ((paired[..., 1] & 0x0F) << 4)).reshape(q.shape[0], -1).contiguous()


def _unpack_u4(qweight: Any, groups: int) -> Any:
    """Expand packed nibble pairs to [rows, groups, 32] values."""
    torch, _, _ = _torch()
    if qweight.ndim != 2 or qweight.shape[1] != groups * (GROUP_SIZE // 2):
        raise ValueError("packed weight shape does not match requested group count")
    packed = qweight.reshape(qweight.shape[0], groups, GROUP_SIZE // 2)
    out = torch.empty((qweight.shape[0], groups, GROUP_SIZE), dtype=torch.uint8, device=qweight.device)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = (packed >> 4) & 0x0F
    return out


def _asymmetric_u4(weight: Any, group_size: int = GROUP_SIZE) -> tuple[Any, Any, Any]:
    """Quantize a matrix to asymmetric per-row, per-group packed UINT4."""
    torch, _, _ = _torch()
    if weight.ndim != 2:
        raise ValueError(f"expected linear weight matrix, got shape {tuple(weight.shape)}")
    rows, cols = weight.shape
    if group_size != GROUP_SIZE:
        raise ValueError(f"Max-Speed format requires group_size={GROUP_SIZE}")
    if cols % group_size:
        raise ValueError(f"weight columns ({cols}) must be divisible by group_size ({group_size})")

    grouped = weight.float().reshape(rows, cols // group_size, group_size)
    min_val = grouped.amin(dim=-1)
    scale = (grouped.amax(dim=-1) - min_val).clamp(min=1e-8) / 15.0
    quant = torch.clamp(torch.round((grouped - min_val[..., None]) / scale[..., None]), 0, 15).to(torch.uint8)
    return _pack_u4(quant), scale.to(torch.float16).contiguous(), min_val.to(torch.float16).contiguous()


def _quantize_lm(state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in sorted(state.items()):
        if key.startswith("layers.") and key.endswith(LM_LINEAR_SUFFIXES) and value.ndim == 2:
            qweight, scales, mins = _asymmetric_u4(value)
            stem = key[:-len(".weight")]
            out[stem + ".qweight"] = qweight
            out[stem + ".scales"] = scales
            out[stem + ".mins"] = mins
        else:
            out[key] = value
    return out


def _copy_reused(source: Path, output_dir: Path) -> list[str]:
    copied = []
    for name in ("ace_dit_hp.safetensors", "ace_decoder_fp16.safetensors"):
        src = source / name
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy2(src, output_dir / name)
        copied.append(name)
    copied.extend(_copy_metadata(source, output_dir))
    return copied


def _rowwise_int8(weight: Any) -> tuple[Any, Any]:
    torch, _, _ = _torch()
    if weight.ndim != 2:
        raise ValueError(f"expected linear weight matrix, got shape {tuple(weight.shape)}")
    rows = weight.float()
    scale = rows.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    quant = torch.round(rows / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return quant.contiguous(), scale.to(torch.float32).contiguous()


def export(input_dir: Path, output_dir: Path, reuse_dit_decoder_from: Path | None = None) -> dict[str, Any]:
    torch, _, _ = _torch()
    output_dir.mkdir(parents=True, exist_ok=True)

    lm = _read(input_dir / "lm/model.safetensors")
    lm_out: dict[str, Any] = {}
    for key, value in lm.items():
        name = key.removeprefix("model.language_model.")
        if name.startswith("layers.") or name.startswith("embed_tokens.") or name.startswith("norm."):
            lm_out[name] = value
    lm_out = _fuse(lm_out, FUSE_GROUPS)
    lm_out = _quantize_lm(lm_out)
    lm_out = {
        k: (v.contiguous() if k.endswith((".scales", ".mins")) else
            v.float().contiguous() if k.endswith((".A_log", ".dt_bias")) else
            v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous())
        for k, v in lm_out.items()
    }

    loop = _read(input_dir / "lm/loop/weights.safetensors")
    log_a, dt_bias = loop["log_a"].float(), loop["dt_bias"].float()
    step = torch.nn.functional.softplus(dt_bias)
    lm_out.update({
        "loop.projection.weight": loop["projection.weight"].to(torch.bfloat16).contiguous(),
        "loop.scale": step.float().contiguous(),
        "loop.decay": torch.exp(-step * torch.exp(log_a)).float().contiguous(),
    })

    dit_file = output_dir / "ace_dit_hp.safetensors"
    decoder_file = output_dir / "ace_decoder_fp16.safetensors"
    if reuse_dit_decoder_from is None:
        dit = _fuse(_read(input_dir / "dit/weights.safetensors"), FUSE_GROUPS)
        dit_out: dict[str, Any] = {}
        for key, value in dit.items():
            is_encoder = key.startswith(("prompt_encoder.", "lyrics_encoder."))
            if is_encoder and key.endswith("embed_tokens.weight"):
                dit_out[key] = value.to(torch.bfloat16).contiguous()
            elif is_encoder and key.endswith(".weight") and value.ndim == 2:
                q, scale = _rowwise_int8(value)
                stem = key[:-len(".weight")]
                dit_out[stem + ".qweight"] = q
                dit_out[stem + ".scale"] = scale
            elif is_encoder:
                dit_out[key] = _cast({key: value}, torch.bfloat16, lambda k: k.endswith(("A_log", "dt_bias")))[key]
            else:
                dit_out[key] = _cast({key: value}, torch.bfloat16,
                                     lambda k: k.endswith(("A_log", "dt_bias", "refiner_scale", "silence_latents")))[key]
        dec = _read(input_dir / "decoder/weights.safetensors")
        dec_out = _cast(dec, torch.float16, lambda k: k.endswith((".bias", ".alpha", ".inverse_beta")))
        dit_info = _save(dit_file, dit_out)
        decoder_info = _save(decoder_file, dec_out)
        copied_metadata = _copy_metadata(input_dir, output_dir)
    else:
        copied_metadata = _copy_metadata(input_dir, output_dir)
        reused_metadata = _copy_reused(reuse_dit_decoder_from, output_dir)
        copied_metadata.extend(item for item in reused_metadata if item not in copied_metadata)
        dit_info = {"file": dit_file.name, "total_bytes": dit_file.stat().st_size}
        decoder_info = {"file": decoder_file.name, "total_bytes": decoder_file.stat().st_size}

    manifest = {
        "format_version": "1.0",
        "base_model": "ACE-Music/ACE-Music-V1-Flash",
        **PROFILE_MANIFEST,
        "activation_dtype": "bf16",
        "quantization_layout": {
            "qweight_dtype": "uint8", "qweight_packing": "low_nibble_even_high_nibble_odd",
            "scale_dtype": "float16", "min_dtype": "float16", "group_size": GROUP_SIZE,
            "formula": "round((x-min)/(max-min).clamp(min=1e-8)*15)", "qrange": [0, 15],
        },
        "files": {
            "lm": _save(output_dir / "ace_lm_u4a16.safetensors", lm_out),
            "dit": dit_info,
            "decoder": decoder_info,
        },
        "copied_metadata": copied_metadata,
    }
    (output_dir / "halo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-dit-decoder-from", type=Path)
    args = parser.parse_args()
    result = export(args.input_dir, args.output_dir, args.reuse_dit_decoder_from)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
