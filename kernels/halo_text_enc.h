#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloTextEncoder HaloTextEncoder;

/* Loads both causal Qwen3.5 text towers from ace_dit_hp.safetensors. */
HaloTextEncoder* halo_text_enc_create(const char* dit_safetensors_path);
void halo_text_enc_destroy(HaloTextEncoder* enc);
/* Writes [len, 1024] FP32 embeddings; returns 0 on success. */
int halo_text_enc_encode_prompt(HaloTextEncoder* enc, const int32_t* token_ids,
                                int len, float* out_f32);
int halo_text_enc_encode_lyrics(HaloTextEncoder* enc, const int32_t* token_ids,
                                int len, float* out_f32);

#ifdef __cplusplus
}
#endif
