//! End-to-end ACE Music V1 Flash pipeline:
//! Chat prompt -> Looped LM (Plan + 32k Music Tokens) -> Causal Text Encoders
//! -> 24-layer Bidirectional Flow DiT (768-frame windows) -> EAR_VAE2 Decoder -> 48 kHz WAV.

use crate::ffi::{AudioDecoder, DitEngine, LmEngine, TextEncoder};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

const SYSTEM_PROMPT: &str = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
const MUSIC_VOCAB_START: i32 = 248_077;
const MUSIC_VOCAB_SIZE: i32 = 32_768;
const IM_END_ID: i32 = 248_046;
const EOS_ID: i32 = 248_044;
const THINK_END_ID: i32 = 248_069;
const WINDOW_FRAMES: usize = 768;
const WINDOW_STRIDE: usize = 512;
const SAMPLE_RATE: u32 = 48_000;

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub style: String,
    pub lyrics: String,
    pub duration_seconds: f64,
    pub seed: u64,
    pub generate_score: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StageMetrics {
    pub lm_plan_sec: f64,
    pub lm_plan_tokens: usize,
    pub lm_music_sec: f64,
    pub lm_music_tokens: usize,
    pub lm_music_tok_s: f64,
    pub text_enc_sec: f64,
    pub dit_sec: f64,
    pub dit_windows: usize,
    pub decoder_sec: f64,
    pub total_sec: f64,
    pub audio_duration_sec: f64,
    pub rtf: f64,
}

pub struct AcePipeline {
    lm: LmEngine,
    text_enc: TextEncoder,
    dit: DitEngine,
    decoder: AudioDecoder,
    lm_tok: Tokenizer,
    dit_tok: Tokenizer,
    logits_buf: Vec<f32>,
    dit_steps: i32,
}

impl AcePipeline {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let t0 = Instant::now();
        let lm_u4 = model_dir.join("ace_lm_u4a16.safetensors");
        let lm_w8 = model_dir.join("ace_lm_w8a16.safetensors");
        let (lm_path, is_max_speed) = if lm_u4.is_file() {
            (lm_u4, true)
        } else {
            (lm_w8, false)
        };
        let dit_steps: i32 = std::env::var("HALO_DIT_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if is_max_speed { 8 } else { 15 });
        let dit_path = model_dir.join("ace_dit_hp.safetensors");
        let dec_path = model_dir.join("ace_decoder_fp16.safetensors");
        let lm_tok_path = model_dir.join("lm/tokenizer.json");
        let dit_tok_path = model_dir.join("dit/tokenizer/tokenizer.json");

        let lm_tok = Tokenizer::from_file(&lm_tok_path)
            .map_err(|e| format!("failed loading {}: {e}", lm_tok_path.display()))?;
        let dit_tok = Tokenizer::from_file(&dit_tok_path)
            .map_err(|e| format!("failed loading {}: {e}", dit_tok_path.display()))?;

        let lm = LmEngine::new(&lm_path, 2, 16384)?;
        let text_enc = TextEncoder::new(&dit_path)?;
        let dit = DitEngine::new(&dit_path)?;
        let decoder = AudioDecoder::new(&dec_path)?;

        tracing::info!(
            "Loaded ACE {} pipeline (dit_steps={dit_steps}) in {:.2}s",
            if is_max_speed { "Max-Speed (U4A16)" } else { "High-Precision (W8A16)" },
            t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            lm,
            text_enc,
            dit,
            decoder,
            lm_tok,
            dit_tok,
            logits_buf: vec![0.0f32; 280_845],
            dit_steps,
        })
    }

    pub fn generate(&mut self, req: &GenerationRequest) -> Result<(Vec<u8>, StageMetrics), String> {
        let total_t0 = Instant::now();
        let dur = req.duration_seconds.clamp(1.0, 600.0);
        let target_frames = (dur * 25.0).floor() as usize;
        let mut rng = StdRng::seed_from_u64(req.seed);

        // 1. Format chat prompt matching upstream contract.py
        let lyrics_clean = normalize_lyrics(&req.lyrics);
        let is_inst = is_instrumental(&lyrics_clean);
        let user_lyrics = if is_inst { "[Instrumental]" } else { &lyrics_clean };
        let user_prompt = format!("# Caption\n{}\n\n# Lyric\n{}\n", req.style.trim(), user_lyrics);
        let chat = format!(
            "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        );

        let prompt_ids: Vec<i32> = self
            .lm_tok
            .encode(chat.as_str(), false)
            .map_err(|e| format!("lm tokenize failed: {e}"))?
            .get_ids()
            .iter()
            .map(|&id| id as i32)
            .collect();

        // 2. LM Plan stage (full vocab, temperature=1.0, top_k=30, top_p=0.9)
        let plan_t0 = Instant::now();
        self.lm.set_vocab_range(-1, 0)?;
        self.lm.capture_graph()?;
        let _res = self.lm.prefill(&prompt_ids)?;
        let mut pos = prompt_ids.len() as i32;

        let mut plan_tokens: Vec<i32> = Vec::with_capacity(256);
        let max_plan_tokens = if req.generate_score { 1024 } else { 320 };
        for _ in 0..max_plan_tokens {
            let n = self.lm.copy_logits(&mut self.logits_buf)?;
            let next_tok = sample_logits(
                &mut self.logits_buf[..n],
                0,
                1.0,
                30,
                0.9,
                1.0,
                &[],
                &mut rng,
            );
            plan_tokens.push(next_tok);
            let _ = self.lm.decode_step(next_tok, pos)?;
            pos += 1;
            if next_tok == THINK_END_ID || next_tok == IM_END_ID || next_tok == EOS_ID {
                break;
            }
        }
        let lm_plan_sec = plan_t0.elapsed().as_secs_f64();

        let plan_u32: Vec<u32> = plan_tokens.iter().map(|&t| t as u32).collect();
        let plan_text = self
            .lm_tok
            .decode(&plan_u32, false)
            .unwrap_or_default();
        let meta = parse_plan_yaml(&plan_text);

        // 3. LM Music stage (sliced 32,768 music vocab, HIP Graph, penalty=1.2, window=50)
        let music_t0 = Instant::now();
        self.lm.set_vocab_range(MUSIC_VOCAB_START, MUSIC_VOCAB_SIZE)?;
        self.lm.capture_graph()?;

        // Run one step on the last plan token? No, `decode_step` above already advanced `pos`
        // on `plan_tokens.last()` with full vocab; re-score the newline or directly sample from
        // the music slice by feeding a single newline/start token? Actually `self.logits_buf`
        // currently holds the full-vocab logits from the last plan token, so grab the first music
        // token directly from `logits_buf[MUSIC_VOCAB_START..MUSIC_VOCAB_START+MUSIC_VOCAB_SIZE]`!
        let mut music_codes: Vec<i64> = Vec::with_capacity(target_frames);
        let mut music_hist: Vec<usize> = Vec::with_capacity(target_frames);

        {
            let slice_start = MUSIC_VOCAB_START as usize;
            let slice_end = slice_start + MUSIC_VOCAB_SIZE as usize;
            let first_id = sample_logits(
                &mut self.logits_buf[slice_start..slice_end],
                MUSIC_VOCAB_START,
                1.0,
                100,
                0.95,
                1.2,
                &[],
                &mut rng,
            );
            let code = (first_id - MUSIC_VOCAB_START) as usize;
            music_codes.push(code as i64);
            music_hist.push(code);
            let _ = self.lm.decode_step(first_id, pos)?;
            pos += 1;
        }

        while music_codes.len() < target_frames {
            let n = self.lm.copy_logits(&mut self.logits_buf)?;
            let win_start = music_hist.len().saturating_sub(50);
            let next_id = sample_logits(
                &mut self.logits_buf[..n],
                MUSIC_VOCAB_START,
                1.0,
                100,
                0.95,
                1.2,
                &music_hist[win_start..],
                &mut rng,
            );
            let code = (next_id - MUSIC_VOCAB_START) as usize;
            music_codes.push(code as i64);
            music_hist.push(code);
            if music_codes.len() < target_frames {
                let _ = self.lm.decode_step(next_id, pos)?;
                pos += 1;
            }
        }
        let lm_music_sec = music_t0.elapsed().as_secs_f64();
        let lm_music_tok_s = music_codes.len() as f64 / lm_music_sec.max(1e-6);

        // 4. Text Encoding (causal W8A16 prompt_encoder + lyrics_encoder)
        let te_t0 = Instant::now();
        let caption = meta.get("caption").map(String::as_str).unwrap_or(req.style.trim());
        let bpm = meta.get("bpm").map(String::as_str).unwrap_or("N/A");
        let ts = meta.get("timesignature").map(String::as_str).unwrap_or("N/A");
        let ks = meta.get("keyscale").map(String::as_str).unwrap_or("N/A");
        let lang = if is_inst {
            "zxx"
        } else {
            meta.get("language").map(String::as_str).unwrap_or("en")
        };

        let prompt_cond = format!(
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{caption}\n\n# Metas\n- bpm: {bpm}\n- timesignature: {ts}\n- keyscale: {ks}\n- duration: {} seconds\n<|endoftext|>\n",
            dur.ceil() as i64
        );
        let lyric_cond = format!(
            "# Languages\n{lang}\n\n# Lyric\n{}<|endoftext|>\n",
            if is_inst { "" } else { &lyrics_clean }
        );

        let p_ids: Vec<i32> = self
            .dit_tok
            .encode(prompt_cond.as_str(), false)
            .map_err(|e| format!("dit prompt tokenize failed: {e}"))?
            .get_ids()
            .iter()
            .take(512)
            .map(|&id| id as i32)
            .collect();
        let l_ids: Vec<i32> = self
            .dit_tok
            .encode(lyric_cond.as_str(), false)
            .map_err(|e| format!("dit lyric tokenize failed: {e}"))?
            .get_ids()
            .iter()
            .take(2048)
            .map(|&id| id as i32)
            .collect();

        let prompt_emb = self.text_enc.encode_prompt(&p_ids)?;
        let lyric_emb = self.text_enc.encode_lyrics(&l_ids)?;
        let text_enc_sec = te_t0.elapsed().as_secs_f64();

        // 5. Windowed DiT Generation (768 frames per window, 256-frame overlap for >30.72s songs)
        let dit_t0 = Instant::now();
        let mut full_latent = vec![0.0f32; target_frames * 128];
        let mut dit_windows = 0usize;
        let mut start = 0usize;
        loop {
            let end = (start + WINDOW_FRAMES).min(target_frames);
            let wlen = end - start;
            let noise = gaussian_noise(wlen * 128, &mut rng);
            let win_lat = self.dit.generate_window(
                &prompt_emb,
                &lyric_emb,
                &music_codes[start..end],
                &noise,
                self.dit_steps,
            )?;
            dit_windows += 1;

            if start == 0 {
                full_latent[..wlen * 128].copy_from_slice(&win_lat);
            } else {
                // Smooth linear crossfade across the overlap region
                let overlap = WINDOW_FRAMES - WINDOW_STRIDE; // 256
                let fade = overlap.min(wlen);
                for f in 0..fade {
                    let alpha = (f as f32) / (fade as f32);
                    let dst = (start + f) * 128;
                    let src = f * 128;
                    for c in 0..128 {
                        full_latent[dst + c] =
                            full_latent[dst + c] * (1.0 - alpha) + win_lat[src + c] * alpha;
                    }
                }
                if wlen > fade {
                    let dst = (start + fade) * 128;
                    let src = fade * 128;
                    full_latent[dst..dst + (wlen - fade) * 128]
                        .copy_from_slice(&win_lat[src..wlen * 128]);
                }
            }
            if end >= target_frames {
                break;
            }
            start += WINDOW_STRIDE;
        }
        let dit_sec = dit_t0.elapsed().as_secs_f64();

        // 6. EAR_VAE2 Audio Decoder -> 48 kHz 16-bit stereo WAV
        let dec_t0 = Instant::now();
        let pcm = self.decoder.decode(&full_latent, target_frames)?;
        let decoder_sec = dec_t0.elapsed().as_secs_f64();

        let target_samples = ((dur * SAMPLE_RATE as f64).round() as usize).min(pcm.len() / 2);
        let wav = encode_wav_pcm16(&pcm[..target_samples * 2], SAMPLE_RATE);

        let total_sec = total_t0.elapsed().as_secs_f64();
        let audio_duration_sec = target_samples as f64 / SAMPLE_RATE as f64;
        let metrics = StageMetrics {
            lm_plan_sec,
            lm_plan_tokens: plan_tokens.len(),
            lm_music_sec,
            lm_music_tokens: music_codes.len(),
            lm_music_tok_s,
            text_enc_sec,
            dit_sec,
            dit_windows,
            decoder_sec,
            total_sec,
            audio_duration_sec,
            rtf: total_sec / audio_duration_sec.max(1e-6),
        };
        Ok((wav, metrics))
    }
}

fn normalize_lyrics(raw: &str) -> String {
    raw.trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .lines()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_instrumental(lyrics: &str) -> bool {
    for line in lyrics.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with('[') && s.ends_with(']') {
            continue;
        }
        return false;
    }
    true
}

fn parse_plan_yaml(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('<') {
            continue;
        }
        if let Some((k, v)) = s.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if !val.is_empty() && !val.eq_ignore_ascii_case("n/a") && !val.eq_ignore_ascii_case("none") {
                map.insert(key, val);
            }
        }
    }
    map
}

fn sample_logits(
    logits: &mut [f32],
    id_offset: i32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    history: &[usize],
    rng: &mut StdRng,
) -> i32 {
    // Window repetition penalty
    if penalty > 1.0 && !history.is_empty() {
        let mut counts: HashMap<usize, u32> = HashMap::new();
        for &tok in history {
            *counts.entry(tok).or_insert(0) += 1;
        }
        for (tok, cnt) in counts {
            if tok < logits.len() {
                let factor = penalty.powi(cnt as i32);
                let v = logits[tok];
                logits[tok] = if v < 0.0 { v * factor } else { v / factor };
            }
        }
    }

    let inv_t = 1.0 / temperature.max(1e-4);
    let k = top_k.max(1).min(logits.len());

    // Partial selection of top-k entries
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, if v.is_finite() { v * inv_t } else { -1e30 }))
        .collect();
    indexed.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k);
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_v = indexed[0].1;
    let mut probs: Vec<(usize, f32)> = indexed
        .iter()
        .map(|&(i, v)| (i, (v - max_v).exp()))
        .collect();
    let sum_all: f32 = probs.iter().map(|&(_, p)| p).sum();
    for (_, p) in &mut probs {
        *p /= sum_all.max(1e-12);
    }

    // Top-p nucleus truncation
    let mut cum = 0.0f32;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        if idx > 0 && cum >= top_p {
            keep = idx;
            break;
        }
        cum += p;
    }
    probs.truncate(keep);
    let kept_sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    let r: f32 = rng.gen::<f32>() * kept_sum;
    let mut acc = 0.0f32;
    for &(tok, p) in &probs {
        acc += p;
        if acc >= r {
            return id_offset + tok as i32;
        }
    }
    id_offset + probs[0].0 as i32
}

fn gaussian_noise(n: usize, rng: &mut StdRng) -> Vec<f32> {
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

fn encode_wav_pcm16(interleaved_stereo: &[f32], sr: u32) -> Vec<u8> {
    let data_bytes = (interleaved_stereo.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    buf.extend_from_slice(&1u16.to_le_bytes());  // PCM format
    buf.extend_from_slice(&2u16.to_le_bytes());  // stereo
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 4).to_le_bytes()); // byte rate
    buf.extend_from_slice(&4u16.to_le_bytes());     // block align
    buf.extend_from_slice(&16u16.to_le_bytes());    // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in interleaved_stereo {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}
