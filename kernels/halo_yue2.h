#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloYue2Engine HaloYue2Engine;

/* Paths refer to the quantized AR and native BF16 MoT/NAR safetensors files. */
HaloYue2Engine* halo_yue2_create(const char* ar_path, const char* nar_path, int max_ctx);
void halo_yue2_destroy(HaloYue2Engine* engine);
int halo_yue2_reset(HaloYue2Engine* engine);
int halo_yue2_set_vocab_range(HaloYue2Engine* engine, int start, int count);

/* Input token IDs and output arrays reside in host memory. */
int halo_yue2_prefill(HaloYue2Engine* engine, const int32_t* token_ids, int length);
int halo_yue2_decode_step(HaloYue2Engine* engine, int32_t token_id, int position);
int halo_yue2_copy_logits(HaloYue2Engine* engine, float* host_logits, int capacity);

/* noise is row-major FP32 [frames,64], latents is row-major FP32 [frames,64]. */
int halo_yue2_nar_synthesize(HaloYue2Engine* engine,
                             const int32_t* ar_tokens, int ar_length,
                             const float* noise, int frames, int steps,
                             int nar_cond_end, float* latents);
const char* halo_yue2_last_error(const HaloYue2Engine* engine);

#ifdef __cplusplus
}
#endif
