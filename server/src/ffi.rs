//! Safe Rust FFI wrappers for libhalo_music.a (LM, Text Encoders, DiT, EAR_VAE2 Decoder).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::Path;

#[repr(C)]
struct HaloStatus {
    code: c_int,
    message: [c_char; 256],
}

#[repr(C)]
struct HaloLmConfig {
    weights_path: *const c_char,
    depth: c_int,
    max_seq_len: c_int,
    music_vocab_start: c_int,
    music_vocab_size: c_int,
}

#[repr(C)]
pub struct HaloLmResult {
    pub logits: *mut f32,
    pub vocab_size: c_int,
    pub vocab_start: c_int,
    pub argmax_token: c_int,
}

#[repr(C)]
struct HaloDitInput {
    prompt_emb: *const f32,
    prompt_tokens: usize,
    lyric_emb: *const f32,
    lyric_tokens: usize,
    music_tokens: *const i64,
    noise: *const f32,
    frames: usize,
    steps: c_int,
}

enum HaloLmEngineRaw {}
enum HaloTextEncoderRaw {}
enum HaloDitEngineRaw {}
enum HaloDecoderRaw {}
enum HaloYue2EngineRaw {}
enum HaloYue2VaeRaw {}

extern "C" {
    fn halo_lm_create(config: *const HaloLmConfig) -> *mut HaloLmEngineRaw;
    fn halo_lm_destroy(engine: *mut HaloLmEngineRaw);
    fn halo_lm_prefill(
        engine: *mut HaloLmEngineRaw,
        token_ids: *const i32,
        length: c_int,
        result: *mut HaloLmResult,
    ) -> c_int;
    fn halo_lm_decode_step(
        engine: *mut HaloLmEngineRaw,
        token_id: i32,
        position: c_int,
        result: *mut HaloLmResult,
    ) -> c_int;
    fn halo_lm_capture_decode_graph(engine: *mut HaloLmEngineRaw) -> c_int;
    fn halo_lm_set_vocab_range(
        engine: *mut HaloLmEngineRaw,
        vocab_start: c_int,
        vocab_size: c_int,
    ) -> c_int;
    fn halo_lm_copy_logits(
        engine: *mut HaloLmEngineRaw,
        host_out: *mut f32,
        max_count: c_int,
    ) -> c_int;

    fn halo_text_enc_create(path: *const c_char) -> *mut HaloTextEncoderRaw;
    fn halo_text_enc_destroy(enc: *mut HaloTextEncoderRaw);
    fn halo_text_enc_encode_prompt(
        enc: *mut HaloTextEncoderRaw,
        token_ids: *const i32,
        len: c_int,
        out_f32: *mut f32,
    ) -> c_int;
    fn halo_text_enc_encode_lyrics(
        enc: *mut HaloTextEncoderRaw,
        token_ids: *const i32,
        len: c_int,
        out_f32: *mut f32,
    ) -> c_int;

    fn halo_dit_create(path: *const c_char) -> *mut HaloDitEngineRaw;
    fn halo_dit_destroy(engine: *mut HaloDitEngineRaw);
    fn halo_dit_generate_window(
        engine: *mut HaloDitEngineRaw,
        input: *const HaloDitInput,
        out_latent_f32: *mut f32,
    ) -> c_int;

    fn halo_decoder_create(path: *const c_char, status: *mut HaloStatus) -> *mut HaloDecoderRaw;
    fn halo_decoder_destroy(dec: *mut HaloDecoderRaw);
    fn halo_decoder_decode(
        dec: *mut HaloDecoderRaw,
        latent_f32: *const f32,
        frames: usize,
        out_pcm_f32: *mut f32,
        out_pcm_cap: usize,
        status: *mut HaloStatus,
    ) -> c_int;

    fn halo_yue2_create(ar_path: *const c_char, nar_path: *const c_char, max_ctx: c_int) -> *mut HaloYue2EngineRaw;
    fn halo_yue2_destroy(engine: *mut HaloYue2EngineRaw);
    fn halo_yue2_set_vocab_range(engine: *mut HaloYue2EngineRaw, start: c_int, count: c_int) -> c_int;
    fn halo_yue2_prefill(engine: *mut HaloYue2EngineRaw, token_ids: *const i32, length: c_int) -> c_int;
    fn halo_yue2_decode_step(engine: *mut HaloYue2EngineRaw, token_id: i32, position: c_int) -> c_int;
    fn halo_yue2_copy_logits(engine: *mut HaloYue2EngineRaw, host_logits: *mut f32, capacity: c_int) -> c_int;
    fn halo_yue2_nar_synthesize(
        engine: *mut HaloYue2EngineRaw,
        ar_tokens: *const i32,
        ar_length: c_int,
        noise: *const f32,
        frames: c_int,
        steps: c_int,
        nar_cond_end: c_int,
        latents: *mut f32,
    ) -> c_int;

    fn halo_yue2_vae_create(path: *const c_char) -> *mut HaloYue2VaeRaw;
    fn halo_yue2_vae_destroy(vae: *mut HaloYue2VaeRaw);
    fn halo_yue2_vae_decode(
        vae: *mut HaloYue2VaeRaw,
        latents_tc: *const f32,
        frames: usize,
        out_pcm_interleaved: *mut f32,
        out_samples_per_ch: *mut usize,
    ) -> c_int;
}

fn cpath(p: &Path) -> Result<CString, String> {
    CString::new(p.to_string_lossy().as_bytes()).map_err(|e| format!("invalid path: {e}"))
}

pub struct LmEngine {
    ptr: *mut HaloLmEngineRaw,
}
unsafe impl Send for LmEngine {}

impl LmEngine {
    pub fn new(weights: &Path, depth: i32, max_seq_len: i32) -> Result<Self, String> {
        let cp = cpath(weights)?;
        let cfg = HaloLmConfig {
            weights_path: cp.as_ptr(),
            depth,
            max_seq_len,
            music_vocab_start: -1,
            music_vocab_size: 0,
        };
        let ptr = unsafe { halo_lm_create(&cfg) };
        if ptr.is_null() {
            return Err(format!("halo_lm_create failed for {}", weights.display()));
        }
        Ok(Self { ptr })
    }

    pub fn set_vocab_range(&mut self, start: i32, size: i32) -> Result<(), String> {
        let rc = unsafe { halo_lm_set_vocab_range(self.ptr, start, size) };
        if rc != 0 {
            return Err(format!("halo_lm_set_vocab_range({start}, {size}) failed"));
        }
        Ok(())
    }

    pub fn capture_graph(&mut self) -> Result<(), String> {
        let rc = unsafe { halo_lm_capture_decode_graph(self.ptr) };
        if rc != 0 {
            return Err("halo_lm_capture_decode_graph failed".to_string());
        }
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[i32]) -> Result<HaloLmResult, String> {
        let mut res = HaloLmResult {
            logits: std::ptr::null_mut(),
            vocab_size: 0,
            vocab_start: 0,
            argmax_token: 0,
        };
        let rc = unsafe { halo_lm_prefill(self.ptr, tokens.as_ptr(), tokens.len() as c_int, &mut res) };
        if rc != 0 {
            return Err("halo_lm_prefill failed".to_string());
        }
        Ok(res)
    }

    pub fn decode_step(&mut self, token_id: i32, position: i32) -> Result<HaloLmResult, String> {
        let mut res = HaloLmResult {
            logits: std::ptr::null_mut(),
            vocab_size: 0,
            vocab_start: 0,
            argmax_token: 0,
        };
        let rc = unsafe { halo_lm_decode_step(self.ptr, token_id, position, &mut res) };
        if rc != 0 {
            return Err(format!("halo_lm_decode_step failed at pos={position}"));
        }
        Ok(res)
    }

    pub fn copy_logits(&self, out: &mut [f32]) -> Result<usize, String> {
        let n = unsafe { halo_lm_copy_logits(self.ptr, out.as_mut_ptr(), out.len() as c_int) };
        if n < 0 {
            return Err("halo_lm_copy_logits failed".to_string());
        }
        Ok(n as usize)
    }
}

impl Drop for LmEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_lm_destroy(self.ptr) };
        }
    }
}

pub struct TextEncoder {
    ptr: *mut HaloTextEncoderRaw,
}
unsafe impl Send for TextEncoder {}

impl TextEncoder {
    pub fn new(dit_weights: &Path) -> Result<Self, String> {
        let cp = cpath(dit_weights)?;
        let ptr = unsafe { halo_text_enc_create(cp.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("halo_text_enc_create failed for {}", dit_weights.display()));
        }
        Ok(Self { ptr })
    }

    pub fn encode_prompt(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; ids.len() * 1024];
        let rc = unsafe {
            halo_text_enc_encode_prompt(self.ptr, ids.as_ptr(), ids.len() as c_int, out.as_mut_ptr())
        };
        if rc != 0 {
            return Err("halo_text_enc_encode_prompt failed".to_string());
        }
        Ok(out)
    }

    pub fn encode_lyrics(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; ids.len() * 1024];
        let rc = unsafe {
            halo_text_enc_encode_lyrics(self.ptr, ids.as_ptr(), ids.len() as c_int, out.as_mut_ptr())
        };
        if rc != 0 {
            return Err("halo_text_enc_encode_lyrics failed".to_string());
        }
        Ok(out)
    }
}

impl Drop for TextEncoder {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_text_enc_destroy(self.ptr) };
        }
    }
}

pub struct DitEngine {
    ptr: *mut HaloDitEngineRaw,
}
unsafe impl Send for DitEngine {}

impl DitEngine {
    pub fn new(dit_weights: &Path) -> Result<Self, String> {
        let cp = cpath(dit_weights)?;
        let ptr = unsafe { halo_dit_create(cp.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("halo_dit_create failed for {}", dit_weights.display()));
        }
        Ok(Self { ptr })
    }

    pub fn generate_window(
        &mut self,
        prompt_emb: &[f32],
        lyric_emb: &[f32],
        music_tokens: &[i64],
        noise: &[f32],
        steps: i32,
    ) -> Result<Vec<f32>, String> {
        let frames = music_tokens.len();
        let inp = HaloDitInput {
            prompt_emb: prompt_emb.as_ptr(),
            prompt_tokens: prompt_emb.len() / 1024,
            lyric_emb: lyric_emb.as_ptr(),
            lyric_tokens: lyric_emb.len() / 1024,
            music_tokens: music_tokens.as_ptr(),
            noise: noise.as_ptr(),
            frames,
            steps,
        };
        let mut latent = vec![0.0f32; frames * 128];
        let rc = unsafe { halo_dit_generate_window(self.ptr, &inp, latent.as_mut_ptr()) };
        if rc != 0 {
            return Err("halo_dit_generate_window failed".to_string());
        }
        Ok(latent)
    }
}

impl Drop for DitEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_dit_destroy(self.ptr) };
        }
    }
}

pub struct AudioDecoder {
    ptr: *mut HaloDecoderRaw,
}
unsafe impl Send for AudioDecoder {}

impl AudioDecoder {
    pub fn new(dec_weights: &Path) -> Result<Self, String> {
        let cp = cpath(dec_weights)?;
        let mut st = HaloStatus { code: 0, message: [0; 256] };
        let ptr = unsafe { halo_decoder_create(cp.as_ptr(), &mut st) };
        if ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(st.message.as_ptr()) }.to_string_lossy();
            return Err(format!("halo_decoder_create failed ({}): {msg}", st.code));
        }
        Ok(Self { ptr })
    }

    pub fn decode(&mut self, latent: &[f32], frames: usize) -> Result<Vec<f32>, String> {
        let mut pcm = vec![0.0f32; frames * 1920 * 2];
        let mut st = HaloStatus { code: 0, message: [0; 256] };
        let rc = unsafe {
            halo_decoder_decode(
                self.ptr,
                latent.as_ptr(),
                frames,
                pcm.as_mut_ptr(),
                pcm.len(),
                &mut st,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(st.message.as_ptr()) }.to_string_lossy();
            return Err(format!("halo_decoder_decode failed ({rc}): {msg}"));
        }
        Ok(pcm)
    }
}

impl Drop for AudioDecoder {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_decoder_destroy(self.ptr) };
        }
    }
}

pub struct Yue2Engine {
    ptr: *mut HaloYue2EngineRaw,
}
unsafe impl Send for Yue2Engine {}

impl Yue2Engine {
    pub fn new(ar_weights: &Path, nar_weights: &Path, max_ctx: i32) -> Result<Self, String> {
        let car = cpath(ar_weights)?;
        let cnar = cpath(nar_weights)?;
        let ptr = unsafe { halo_yue2_create(car.as_ptr(), cnar.as_ptr(), max_ctx) };
        if ptr.is_null() {
            return Err(format!("halo_yue2_create failed for {}", ar_weights.display()));
        }
        Ok(Self { ptr })
    }

    pub fn set_vocab_range(&mut self, start: i32, count: i32) -> Result<(), String> {
        let rc = unsafe { halo_yue2_set_vocab_range(self.ptr, start, count) };
        if rc != 0 { return Err("halo_yue2_set_vocab_range failed".to_string()); }
        Ok(())
    }

    pub fn prefill(&mut self, token_ids: &[i32]) -> Result<(), String> {
        let rc = unsafe { halo_yue2_prefill(self.ptr, token_ids.as_ptr(), token_ids.len() as c_int) };
        if rc != 0 { return Err("halo_yue2_prefill failed".to_string()); }
        Ok(())
    }

    pub fn decode_step(&mut self, token_id: i32, position: i32) -> Result<(), String> {
        let rc = unsafe { halo_yue2_decode_step(self.ptr, token_id, position) };
        if rc != 0 { return Err("halo_yue2_decode_step failed".to_string()); }
        Ok(())
    }

    pub fn copy_logits(&mut self, dst: &mut [f32]) -> Result<(), String> {
        let rc = unsafe { halo_yue2_copy_logits(self.ptr, dst.as_mut_ptr(), dst.len() as c_int) };
        if rc != 0 { return Err("halo_yue2_copy_logits failed".to_string()); }
        Ok(())
    }

    pub fn nar_synthesize(
        &mut self,
        ar_tokens: &[i32],
        noise: &[f32],
        frames: usize,
        steps: i32,
    ) -> Result<Vec<f32>, String> {
        let mut lat = vec![0.0f32; frames * 64];
        let rc = unsafe {
            halo_yue2_nar_synthesize(
                self.ptr,
                ar_tokens.as_ptr(),
                ar_tokens.len() as c_int,
                noise.as_ptr(),
                frames as c_int,
                steps,
                0,
                lat.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err("halo_yue2_nar_synthesize failed".to_string());
        }
        Ok(lat)
    }
}

impl Drop for Yue2Engine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_yue2_destroy(self.ptr) };
        }
    }
}

pub struct Yue2Vae {
    ptr: *mut HaloYue2VaeRaw,
}
unsafe impl Send for Yue2Vae {}

impl Yue2Vae {
    pub fn new(vae_weights: &Path) -> Result<Self, String> {
        let cp = cpath(vae_weights)?;
        let ptr = unsafe { halo_yue2_vae_create(cp.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("halo_yue2_vae_create failed for {}", vae_weights.display()));
        }
        Ok(Self { ptr })
    }

    pub fn decode(&mut self, latents_tc: &[f32], frames: usize) -> Result<Vec<f32>, String> {
        let mut pcm = vec![0.0f32; frames * 1920 * 2];
        let mut out_samples: usize = 0;
        let rc = unsafe {
            halo_yue2_vae_decode(
                self.ptr,
                latents_tc.as_ptr(),
                frames,
                pcm.as_mut_ptr(),
                &mut out_samples,
            )
        };
        if rc != 0 {
            return Err("halo_yue2_vae_decode failed".to_string());
        }
        pcm.truncate(out_samples * 2);
        Ok(pcm)
    }
}

impl Drop for Yue2Vae {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { halo_yue2_vae_destroy(self.ptr) };
        }
    }
}
