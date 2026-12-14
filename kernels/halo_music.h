#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloDecoder HaloDecoder;

typedef struct HaloStatus {
    int code;
    char message[256];
} HaloStatus;

/* Create an EAR_VAE2 decoder from an FP16 safetensors checkpoint. */
HaloDecoder* halo_decoder_create(const char* safetensors_path, HaloStatus* status);
void halo_decoder_destroy(HaloDecoder* decoder);

/* Decode [frames, 128] float32 latents into interleaved [samples, 2] float32 PCM.
 * The output buffer must hold frames * 1920 * 2 floats. */
int halo_decoder_decode(HaloDecoder* decoder, const float* latent, size_t frames,
                        float* pcm_stereo, size_t pcm_float_capacity,
                        HaloStatus* status);

/* Future shared-library entry points reserved for the LM and DiT engines. */
typedef struct HaloLm HaloLm;
typedef struct HaloDit HaloDit;

#ifdef __cplusplus
}
#endif
