#!/usr/bin/env python3
"""Export ACE Music V1 Flash weights to the Halo high-precision layout."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


def _torch():
    try:
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError as exc:
        raise RuntimeError("export requires torch and safetensors") from exc
    return torch, load_file, save_file


def _fuse(state: dict[str, Any], groups: tuple[tuple[str, tuple[str, ...]], ...]) -> dict[str, Any]:
    """Join named row-wise projections while retaining all unrelated tensors."""
    out = dict(state)
    for output_name, names in groups:
        for key in sorted(tuple(out)):
            if not key.endswith(names[0] + ".weight"):
                continue
            stem = key[: -len(names[0] + ".weight")]
            keys = [stem + name + ".weight" for name in names]
            if not all(item in out for item in keys):
                continue
            fused = stem + output_name + ".weight"
            if fused in out:
                raise ValueError(f"fused projection already exists: {fused}")
            torch, _, _ = _torch()
            out[fused] = torch.cat([out.pop(item) for item in keys], dim=0).contiguous()
    return out


FUSE_GROUPS = (
    ("in_proj_qkvzba", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")),
    ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
    ("gate_up_proj", ("gate_proj", "up_proj")),
)


def _rowwise_int8(weight: Any) -> tuple[Any, Any]:
    torch, _, _ = _torch()
    if weight.ndim != 2:
        raise ValueError(f"expected linear weight matrix, got shape {tuple(weight.shape)}")
    rows = weight.float()
    scale = rows.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    quant = torch.round(rows / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return quant.contiguous(), scale.to(torch.float32).contiguous()


def _quantize(state: dict[str, Any], should_quantize) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in sorted(state.items()):
        if key.endswith(".weight") and value.ndim == 2 and should_quantize(key):
            qweight, scale = _rowwise_int8(value)
            stem = key[:-len(".weight")]
            out[stem + ".qweight"] = qweight
            out[stem + ".scale"] = scale
        else:
            out[key] = value
    return out


def _cast(state: dict[str, Any], dtype: Any, keep_fp32) -> dict[str, Any]:
    torch, _, _ = _torch()
    return {
        key: (value.float().contiguous() if keep_fp32(key) else value.to(dtype).contiguous())
        if value.is_floating_point() else value.contiguous()
        for key, value in state.items()
    }


def _read(path: Path) -> dict[str, Any]:
    _, load_file, _ = _torch()
    if not path.is_file():
        raise FileNotFoundError(path)
    return load_file(str(path), device="cpu")


def _save(path: Path, tensors: dict[str, Any]) -> dict[str, Any]:
    _, _, save_file = _torch()
    if not tensors:
        raise ValueError(f"no tensors selected for {path.name}")
    save_file(tensors, str(path))
    return {"file": path.name, "tensor_count": len(tensors),
            "total_bytes": sum(t.numel() * t.element_size() for t in tensors.values())}


def _copy_metadata(source: Path, dest: Path) -> list[str]:
    copied = []
    candidates = ["config.json", "lm/config.json", "lm/loop/config.json",
                  "dit/config.json", "decoder/config.json"]
    lm_dir = source / "lm"
    if lm_dir.is_dir():
        candidates.extend(str(p.relative_to(source)) for p in lm_dir.glob("tokenizer*.json") if p.is_file())
    dit_tok = source / "dit/tokenizer"
    if dit_tok.is_dir():
        candidates.extend(str(p.relative_to(source)) for p in dit_tok.rglob("*") if p.is_file())
    for rel in candidates:
        src = source / rel
        if src.is_file():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            copied.append(rel)
    return copied


def export(input_dir: Path, output_dir: Path, act_dtype: str = "bf16") -> dict[str, Any]:
    torch, _, _ = _torch()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[act_dtype]
    output_dir.mkdir(parents=True, exist_ok=True)

    lm = _read(input_dir / "lm/model.safetensors")
    lm_out: dict[str, Any] = {}
    for key, value in lm.items():
        name = key.removeprefix("model.language_model.")
        if name.startswith("layers.") or name.startswith("embed_tokens.") or name.startswith("norm."):
            lm_out[name] = value
    lm_out = _fuse(lm_out, FUSE_GROUPS)
    lm_linear = (".in_proj_qkvzba.weight", ".out_proj.weight", ".qkv_proj.weight",
                 ".o_proj.weight", ".gate_up_proj.weight", ".down_proj.weight")
    lm_out = _quantize(lm_out, lambda k: k.startswith("layers.") and k.endswith(lm_linear))
    lm_out = _cast(lm_out, dtype, lambda k: k.endswith((".A_log", ".dt_bias", ".scale")))

    loop = _read(input_dir / "lm/loop/weights.safetensors")
    log_a, dt_bias = loop["log_a"].float(), loop["dt_bias"].float()
    step = torch.nn.functional.softplus(dt_bias)
    loop_out = {
        "projection.weight": loop["projection.weight"].to(dtype),
        "scale": step.float(),
        "decay": torch.exp(-step * torch.exp(log_a)).float(),
    }
    lm_out.update({"loop." + k: v.contiguous() for k, v in loop_out.items()})

    dit = _read(input_dir / "dit/weights.safetensors")
    dit = _fuse(dit, FUSE_GROUPS)
    dit_out: dict[str, Any] = {}
    for key, value in dit.items():
        is_encoder = key.startswith(("prompt_encoder.", "lyrics_encoder."))
        if is_encoder and key.endswith("embed_tokens.weight"):
            dit_out[key] = value.to(dtype).contiguous()
        elif is_encoder and key.endswith(".weight") and value.ndim == 2:
            q, s = _rowwise_int8(value)
            stem = key[:-len(".weight")]
            dit_out[stem + ".qweight"] = q
            dit_out[stem + ".scale"] = s
        elif is_encoder:
            dit_out[key] = _cast({key: value}, dtype, lambda k: k.endswith(("A_log", "dt_bias")))[key]
        else:
            dit_out[key] = _cast({key: value}, dtype,
                                 lambda k: k.endswith(("A_log", "dt_bias", "refiner_scale", "silence_latents")))[key]

    dec = _read(input_dir / "decoder/weights.safetensors")
    dec_out = _cast(dec, torch.float16, lambda k: k.endswith((".bias", ".alpha", ".inverse_beta")))

    manifest = {
        "format_version": "1.0", "base_model": "ACE-Music/ACE-Music-V1-Flash",
        "activation_dtype": act_dtype, "quantization": "symmetric_per_row_int8_weight_only",
        "quantization_layout": {"qweight_dtype": "int8", "scale_dtype": "float32",
                               "scale_axis": "row", "formula": "max(abs(row))/127.0",
                               "qrange": [-127, 127]},
        "files": {
            "lm": _save(output_dir / "ace_lm_w8a16.safetensors", lm_out),
            "dit": _save(output_dir / "ace_dit_hp.safetensors", dit_out),
            "decoder": _save(output_dir / "ace_decoder_fp16.safetensors", dec_out),
        },
        "copied_metadata": _copy_metadata(input_dir, output_dir),
    }
    (output_dir / "halo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--act-dtype", choices=("fp16", "bf16"), default="bf16")
    args = parser.parse_args()
    result = export(args.input_dir, args.output_dir, args.act_dtype)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
