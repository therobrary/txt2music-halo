#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloDitEngine HaloDitEngine;

typedef struct HaloDitInput {
    const float* prompt_emb;   /* [P, 1024] */
    size_t prompt_tokens;
    const float* lyric_emb;    /* [L, 1024] */
    size_t lyric_tokens;
    const int64_t* music_tokens; /* [S] */
    const float* noise;        /* [S, 128] */
    size_t frames;
    int steps;                 /* AB3 intervals: 15 (16 NFE HP) or 8-10 (9-11 NFE MS); <=0 -> 15 */
} HaloDitInput;

/* Loads and validates the DiT checkpoint. Returns NULL on failure. */
HaloDitEngine* halo_dit_create(const char* safetensors_path);
void halo_dit_destroy(HaloDitEngine* engine);
/* Writes [frames, 128] FP32 latents; returns 0 on success. */
int halo_dit_generate_window(HaloDitEngine* engine, const HaloDitInput* input,
                             float* latent);

#ifdef __cplusplus
}
#endif
