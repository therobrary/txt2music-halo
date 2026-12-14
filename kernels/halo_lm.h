#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloLmEngine HaloLmEngine;

typedef struct HaloLmConfig {
    const char* weights_path;
    int depth;                 /* 1, 2, or 3 loop visits */
    int max_seq_len;
    int music_vocab_start;     /* negative disables sliced output */
    int music_vocab_size;      /* normally 32768 */
} HaloLmConfig;

typedef struct HaloLmResult {
    float* logits;             /* device pointer, owned by engine */
    int vocab_size;
    int vocab_start;
    int argmax_token;
} HaloLmResult;

HaloLmEngine* halo_lm_create(const HaloLmConfig* config);
void halo_lm_destroy(HaloLmEngine* engine);
int halo_lm_prefill(HaloLmEngine* engine, const int32_t* token_ids, int length,
                    HaloLmResult* result);
int halo_lm_decode_step(HaloLmEngine* engine, int32_t token_id, int position,
                        HaloLmResult* result);
int halo_lm_decode_step_device(HaloLmEngine* engine, const int32_t* token_id_device,
                               const int32_t* position_device, HaloLmResult* result);
int halo_lm_capture_decode_graph(HaloLmEngine* engine);
/* Switch active vocab slice (invalidates captured decode graph until recaptured). */
int halo_lm_set_vocab_range(HaloLmEngine* engine, int vocab_start, int vocab_size);
/* Copy active logits [vocab_size] from device to host buffer. */
int halo_lm_copy_logits(HaloLmEngine* engine, float* host_out, int max_count);
const char* halo_lm_last_error(const HaloLmEngine* engine);

#ifdef __cplusplus
}
#endif
