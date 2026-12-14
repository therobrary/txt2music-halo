//! YuE2-3B end-to-end text-to-music pipeline on Strix Halo (gfx1151).
//! Implements exact `yue2-native-v1` prompting, pure-Rust `qwen.tiktoken` byte-level BPE,
//! AR ABC planning + 25 Hz semantic codec decoding, NAR midpoint flow matching, and Oobleck 1D VAE decode.

use crate::ace_pipeline::{GenerationRequest, StageMetrics};
use crate::ffi::{Yue2Engine, Yue2Vae};
use base64::Engine as _;
use fancy_regex::Regex;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

const EOD: i32 = 151643;
const ABC_START: i32 = 151847;
const ABC_END: i32 = 151848;
const MUSIC_START: i32 = 151851;
const MUSIC_END: i32 = 151852;
const CODEC_SIZE: usize = 32768;
const VOCAB_SIZE: usize = 184704;
const SAMPLE_RATE: u32 = 48000;

struct TiktokenBpe {
    ranks: HashMap<Vec<u8>, i32>,
    pattern: Regex,
}

impl TiktokenBpe {
    fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        let mut ranks = HashMap::with_capacity(160_000);
        for line in raw.lines() {
            let mut it = line.split_whitespace();
            let (Some(b64), Some(r_str)) = (it.next(), it.next()) else { continue };
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| format!("tiktoken b64 error: {e}"))?;
            let rank: i32 = r_str.parse().map_err(|e| format!("tiktoken rank error: {e}"))?;
            ranks.insert(bytes, rank);
        }
        let pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let pattern = Regex::new(pat).map_err(|e| format!("regex error: {e}"))?;
        Ok(Self { ranks, pattern })
    }

    fn bpe_piece(&self, piece: &[u8]) -> Vec<i32> {
        if let Some(&r) = self.ranks.get(piece) {
            return vec![r];
        }
        if piece.len() <= 1 {
            return piece
                .iter()
                .filter_map(|&b| self.ranks.get(&vec![b]).copied())
                .collect();
        }
        // Standard tiktoken merge loop over byte spans
        let mut parts: Vec<(usize, i32)> = (0..=piece.len()).map(|i| (i, i32::MAX)).collect();
        let get_rank = |parts: &[(usize, i32)], i: usize| -> i32 {
            if i + 2 < parts.len() {
                let slice = &piece[parts[i].0..parts[i + 2].0];
                self.ranks.get(slice).copied().unwrap_or(i32::MAX)
            } else {
                i32::MAX
            }
        };
        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }
        while parts.len() > 2 {
            let mut best_rank = i32::MAX;
            let mut best_idx = usize::MAX;
            for (i, &(_, r)) in parts.iter().enumerate().take(parts.len() - 2) {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == i32::MAX {
                break;
            }
            parts.remove(best_idx + 1);
            parts[best_idx].1 = get_rank(&parts, best_idx);
            if best_idx > 0 {
                parts[best_idx - 1].1 = get_rank(&parts, best_idx - 1);
            }
        }
        let mut out = Vec::with_capacity(parts.len() - 1);
        for w in parts.windows(2) {
            if let Some(&r) = self.ranks.get(&piece[w[0].0..w[1].0]) {
                out.push(r);
            }
        }
        out
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        for m in self.pattern.find_iter(text).flatten() {
            ids.extend(self.bpe_piece(m.as_str().as_bytes()));
        }
        ids
    }
}

fn sample_top_k_top_p(
    logits: &mut [f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rep_penalty: f32,
    recent_rel: &[usize],
    rng: &mut StdRng,
) -> usize {
    if (rep_penalty - 1.0).abs() > 1e-6 {
        for &idx in recent_rel {
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= rep_penalty;
                } else {
                    logits[idx] *= rep_penalty;
                }
            }
        }
    }
    if temp <= 1e-5 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
    }
    let inv_t = 1.0 / temp;
    let k = top_k.min(logits.len()).max(1);
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0f32;
    for (idx, v) in pairs {
        let p = (v - max_v).exp();
        sum += p;
        probs.push((idx, p));
    }
    let inv_s = 1.0 / sum.max(1e-12);
    let mut cum = 0.0f32;
    let mut keep = probs.len();
    for (i, (_, p)) in probs.iter_mut().enumerate() {
        *p *= inv_s;
        cum += *p;
        if cum >= top_p {
            keep = i + 1;
            break;
        }
    }
    probs.truncate(keep);
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut r = rng.gen::<f32>() * total;
    for &(idx, p) in &probs {
        r -= p;
        if r <= 0.0 {
            return idx;
        }
    }
    probs[0].0
}

fn box_muller_noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1: f32 = rng.gen::<f32>().max(1e-7);
        let u2: f32 = rng.gen::<f32>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < n {
            out.push(r * theta.sin());
        }
    }
    out
}

fn encode_wav_i16(pcm_interleaved: &[f32], sample_rate: u32) -> Vec<u8> {
    let num_samples = pcm_interleaved.len();
    let data_bytes = (num_samples * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&2u16.to_le_bytes()); // stereo
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm_interleaved {
        let clamped = s.clamp(-1.0, 1.0);
        let v = (clamped * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

pub struct Yue2Pipeline {
    engine: Yue2Engine,
    vae: Yue2Vae,
    tok: TiktokenBpe,
    logits_buf: Vec<f32>,
    nar_steps: i32,
    pub profile: String,
}

impl Yue2Pipeline {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let t0 = Instant::now();
        let ar_u4 = model_dir.join("yue2_ar_u4a16.safetensors");
        let ar_w8 = model_dir.join("yue2_ar_w8a16.safetensors");
        let (ar_path, is_ms) = if ar_u4.is_file() {
            (ar_u4, true)
        } else {
            (ar_w8, false)
        };
        let nar_path = model_dir.join("yue2_nar_bf16.safetensors");
        let vae_path = model_dir.join("yue2_vae_fp16.safetensors");
        let tik_path = model_dir.join("qwen.tiktoken");
        let nar_steps: i32 = std::env::var("HALO_NAR_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if is_ms { 8 } else { 16 });
        let max_ctx: i32 = std::env::var("HALO_MAX_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8192);

        let tok = TiktokenBpe::from_file(&tik_path)?;
        let engine = Yue2Engine::new(&ar_path, &nar_path, max_ctx)?;
        let vae = Yue2Vae::new(&vae_path)?;
        let profile = if is_ms { "yue2-ms" } else { "yue2-hp" }.to_string();
        tracing::info!(
            "Loaded YuE2 {} pipeline (nar_steps={nar_steps}, max_ctx={max_ctx}) in {:.2}s",
            profile,
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            engine,
            vae,
            tok,
            logits_buf: vec![0.0f32; VOCAB_SIZE],
            nar_steps,
            profile,
        })
    }

    pub fn generate(&mut self, req: &GenerationRequest) -> Result<(Vec<u8>, StageMetrics), String> {
        let t_total = Instant::now();
        let mut rng = StdRng::seed_from_u64(req.seed);
        let dur_s = req.duration_seconds.clamp(5.0, 240.0);
        let target_frames = ((dur_s * 25.0).round() as usize).max(25);

        // Build yue2-native-v1 prompt
        // Use cot="full" when generate_score is true, else cot="off" for direct high-speed generation
        let use_cot = req.generate_score;
        let instr = if use_cot {
            "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions."
        } else {
            "Generate music with codec tokens from the given conditions."
        };
        let prompt_text = format!("{instr}\n[Tags]\n{}\n[Lyrics]\n{}\n", req.style, req.lyrics);

        let t_plan = Instant::now();
        let mut prefix: Vec<i32> = Vec::with_capacity(512);
        prefix.push(EOD);
        prefix.extend(self.tok.encode(&prompt_text));
        prefix.push(ABC_START);

        let mut pos: i32;
        if use_cot {
            self.engine.set_vocab_range(0, VOCAB_SIZE as i32)?;
            self.engine.prefill(&prefix)?;
            pos = prefix.len() as i32;
            let mut recent: Vec<usize> = Vec::new();
            for step in 0..2048usize {
                self.engine.copy_logits(&mut self.logits_buf[..VOCAB_SIZE])?;
                // Disallow MUSIC_START/CODEC during ABC
                for id in (MUSIC_START as usize)..VOCAB_SIZE {
                    self.logits_buf[id] = f32::NEG_INFINITY;
                }
                if step < 32 {
                    self.logits_buf[ABC_END as usize] = f32::NEG_INFINITY;
                }
                let win_start = recent.len().saturating_sub(100);
                let next = sample_top_k_top_p(
                    &mut self.logits_buf[..VOCAB_SIZE],
                    0.7,
                    30,
                    0.9,
                    1.005,
                    &recent[win_start..],
                    &mut rng,
                ) as i32;
                prefix.push(next);
                recent.push(next as usize);
                self.engine.decode_step(next, pos)?;
                pos += 1;
                if next == ABC_END {
                    break;
                }
            }
            if *prefix.last().unwrap_or(&0) != ABC_END {
                prefix.push(ABC_END);
                self.engine.decode_step(ABC_END, pos)?;
                pos += 1;
            }
            prefix.push(MUSIC_START);
            self.engine.set_vocab_range(MUSIC_END, (CODEC_SIZE + 1) as i32)?;
            self.engine.decode_step(MUSIC_START, pos)?;
            pos += 1;
        } else {
            prefix.push(ABC_END);
            prefix.push(MUSIC_START);
            self.engine.set_vocab_range(MUSIC_END, (CODEC_SIZE + 1) as i32)?;
            self.engine.prefill(&prefix)?;
            pos = prefix.len() as i32;
        }
        let lm_plan_sec = t_plan.elapsed().as_secs_f64();

        // Semantic codec generation (25 Hz, restricted 32769 vocab = [MUSIC_END, CODEC_OFFSET..+32768))
        // Honor natural MUSIC_END after min_frames (200 = 8s, matching upstream yue2_generation_config.json)
        // and use duration_seconds as the upper cap (max_frames), avoiding forced silent/static tails!
        let t_music = Instant::now();
        let sub_len = CODEC_SIZE + 1;
        let min_frames = 200usize.min(target_frames);
        let mut codec_tokens: Vec<i32> = Vec::with_capacity(target_frames);
        let mut recent_rel: Vec<usize> = Vec::new();
        for step in 0..target_frames {
            self.engine.copy_logits(&mut self.logits_buf[..sub_len])?;
            if step < min_frames {
                self.logits_buf[0] = f32::NEG_INFINITY;
            }
            let win_start = recent_rel.len().saturating_sub(50);
            let rel = sample_top_k_top_p(
                &mut self.logits_buf[..sub_len],
                1.0,
                100,
                0.95,
                1.2,
                &recent_rel[win_start..],
                &mut rng,
            );
            let tok = MUSIC_END + rel as i32;
            if tok == MUSIC_END {
                break;
            }
            codec_tokens.push(tok);
            recent_rel.push(rel);
            if step + 1 < target_frames {
                self.engine.decode_step(tok, pos)?;
                pos += 1;
            }
        }
        if codec_tokens.is_empty() {
            return Err("YuE2 emitted MUSIC_END before producing any codec tokens".to_string());
        }
        let lm_music_sec = t_music.elapsed().as_secs_f64();
        let lm_music_tok_s = codec_tokens.len() as f64 / lm_music_sec.max(1e-6);

        // NAR Flow-Matching Synthesis (single chunk when prefix + frames + 3 <= 8192, else chunked)
        let t_nar = Instant::now();
        let noise = box_muller_noise(codec_tokens.len() * 64, req.seed);
        let max_chunk_frames = (8192usize.saturating_sub(prefix.len() + 4) / 2).max(256);
        let mut all_latents: Vec<f32> = Vec::with_capacity(codec_tokens.len() * 64);
        let mut a = 0usize;
        while a < codec_tokens.len() {
            let b = (a + max_chunk_frames).min(codec_tokens.len());
            let mut ar_seq = Vec::with_capacity(prefix.len() + (b - a) + 1);
            ar_seq.extend_from_slice(&prefix);
            ar_seq.extend_from_slice(&codec_tokens[a..b]);
            ar_seq.push(MUSIC_END);
            let lat = self.engine.nar_synthesize(
                &ar_seq,
                &noise[a * 64..b * 64],
                b - a,
                self.nar_steps,
            )?;
            all_latents.extend_from_slice(&lat);
            a = b;
        }
        let dit_sec = t_nar.elapsed().as_secs_f64();

        // Oobleck 1D VAE Decode (FP16 convs + F32 SnakeBeta)
        let t_dec = Instant::now();
        let mut pcm = self.vae.decode(&all_latents, codec_tokens.len())?;
        let target_samples = ((dur_s * SAMPLE_RATE as f64).round() as usize) * 2;
        if pcm.len() > target_samples {
            pcm.truncate(target_samples);
        }
        let wav = encode_wav_i16(&pcm, SAMPLE_RATE);
        let decoder_sec = t_dec.elapsed().as_secs_f64();

        let total_sec = t_total.elapsed().as_secs_f64();
        let audio_sec = (pcm.len() / 2) as f64 / SAMPLE_RATE as f64;
        let metrics = StageMetrics {
            lm_plan_sec,
            lm_plan_tokens: prefix.len(),
            lm_music_sec,
            lm_music_tokens: codec_tokens.len(),
            lm_music_tok_s,
            text_enc_sec: 0.0,
            dit_sec,
            dit_windows: 1,
            decoder_sec,
            total_sec,
            audio_duration_sec: audio_sec,
            rtf: total_sec / audio_sec.max(1e-6),
        };
        Ok((wav, metrics))
    }
}
