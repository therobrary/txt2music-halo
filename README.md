# txt2music-halo

A shared AMD **Strix Halo (`gfx1151`, Radeon 8060S)** HIP + Rust text-to-music inference engine for **ACE Music V1 Flash** and **YuE2-3B**.

- **Shared HIP kernel library (`kernels/libhalo_music.a`):** MIOpen-free custom HIP kernels + `hipBLASLt` BF16/FP16 WMMA GEMMs + Split-K GQA + HIP Graph decode capture.
- **Rust `axum` server (`server/`):** OpenAI/audio-api compatible HTTP server (`/health`, `POST /v1/music/generations`, `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/audio`) plus `--cli` offline mode with automatic `ace` / `yue2` family & `hp` / `ms` profile detection.
- **Container image:** `txt2music-halo:gfx1151` (`1.02 GB`, `FROM rocm102-min:gfx1151`, non-root `3000:3000`, read-only rootfs compatible).

## Published Hugging Face Weights

| Model / Profile | Hugging Face Repo | Precision |
|---|---|---|
| **ACE Music V1 Flash — High-Precision (`ace-hp`)** | [`robrary/ace-music-v1-flash-w8a16-halo`](https://huggingface.co/robrary/ace-music-v1-flash-w8a16-halo) | W8A16 LM (BF16 act) + W8A16 Text Encoders + BF16 DiT (16 NFE AB3) + FP16 Decoder (`56.3 dB` SNR) |
| **ACE Music V1 Flash — Max-Speed (`ace-ms`)** | [`robrary/ace-music-v1-flash-u4a16-halo`](https://huggingface.co/robrary/ace-music-v1-flash-u4a16-halo) | Asymmetric U4A16 (`g=32`) LM + W8A16 Text Encoders + BF16 DiT (9 NFE AB3) + FP16 Decoder |
| **YuE2-3B — High-Precision (`yue2-hp`)** | [`robrary/yue2-3b-w8a16-halo`](https://huggingface.co/robrary/yue2-3b-w8a16-halo) | W8A16 AR MoT + BF16 NAR (16-step midpoint, WMMA Attn, `34.7 dB` SNR) + FP16 Oobleck VAE (`52.8 dB` SNR) |
| **YuE2-3B — Max-Speed (`yue2-ms`)** | [`robrary/yue2-3b-u4a16-halo`](https://huggingface.co/robrary/yue2-3b-u4a16-halo) | Asymmetric U4A16 (`g=32`) AR MoT + BF16 NAR (8-step midpoint, WMMA Attn) + FP16 Oobleck VAE |

## Benchmarks (`library` — Ryzen AI MAX+ 395 / Radeon 8060S `gfx1151`, ROCm 10.2.0)

### ACE Music V1 Flash (`:8234`)

| Prompt | `audiocpp` Q8_0 (baseline) | `ace-hp` (High-Precision) | **`ace-ms` (Max-Speed)** | Max-Speed vs `audiocpp` | `ace-ms` LM Speed |
|---|---:|---:|---:|---:|---:|
| `inst_30s` (30 s) | `74.11 s` (`2.47×`) | `21.40 s` (`0.71×` · `3.46×`) | **`15.42 s`** (`0.51×` RTF) | **`4.81×`** | `124.0 tok/s` |
| `vocal_60s` (60 s) | `172.28 s` (`2.87×`) | `42.94 s` (`0.72×` · `4.01×`) | **`30.91 s`** (`0.52×` RTF) | **`5.57×`** | `122.6 tok/s` |
| `vocal_180s` (180 s) | `526.81 s` (`2.93×`) | `124.72 s` (`0.69×` · `4.22×`) | **`88.72 s`** (`0.49×` RTF) | **`5.94×`** | `116.0 tok/s` |

### YuE2-3B (`:8232`)

| Prompt | `audiocpp` Q8_0 (baseline) | `yue2-hp` (High-Precision) | **`yue2-ms` (Max-Speed)** | Max-Speed vs `audiocpp` | `yue2-ms` AR Speed |
|---|---:|---:|---:|---:|---:|
| `yue2_vocal_30s` (30 s) | `48.08 s` *(cold, `1.60×`)* | `13.92 s` (`0.46×` RTF) | **`8.77 s`** (`0.29×` RTF) | **`5.48×`** | `152.5 tok/s` |
| `yue2_vocal_60s` (60 s) | `32.05 s` *(warm, `0.53×`)* | `32.92 s` (`0.55×` RTF) | **`20.41 s`** (`0.34×` RTF) | **`1.57×` warm** | `135.1 tok/s` |
| `yue2_vocal_180s` (180 s) | — | — | **`99.56 s`** (`0.55×` RTF) | — | `91.0 tok/s` |

*(YuE2 peak GPU footprint: `~7.2 GiB` vs `19.9 GiB` GTT on `audiocpp`.)*

## Layout

- `kernels/` — shared `libhalo_music.a` HIP kernels (`lm_ops.hip`, `lm_engine.hip`, `text_encoder.hip`, `dit_engine.hip`, `audio_decoder.hip`, `yue2_engine.hip`, `yue2_vae.hip`).
- `quantize/` — offline safetensors exporters (`export_ace_hp.py`, `export_ace_ms.py`, `export_yue2.py`).
- `server/` — Rust `axum` service + CLI (`ace_pipeline.rs`, `yue2_pipeline.rs`, `ffi.rs`, `main.rs`).
- `bench/` — fixed prompts, accuracy parity, and end-to-end benchmark JSONs.
- `Dockerfile` — multi-stage `gfx1151` build on `rocm102-min:gfx1151`.
