#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloYue2Vae HaloYue2Vae;

HaloYue2Vae* halo_yue2_vae_create(const char* safetensors_path);
void halo_yue2_vae_destroy(HaloYue2Vae* vae);

/*
 * Decode YuE2 Oobleck 1D VAE latents [frames, 64] (row-major FP32)
 * into interleaved stereo FP32 PCM [out_samples, 2].
 * Natural output length per channel is 1920 * frames - 64.
 * Caller allocates out_pcm_interleaved with at least 2 * (1920 * frames) floats.
 */
int halo_yue2_vae_decode(
    HaloYue2Vae* vae,
    const float* latents_tc,
    size_t frames,
    float* out_pcm_interleaved,
    size_t* out_samples_per_ch);

#ifdef __cplusplus
}
#endif
