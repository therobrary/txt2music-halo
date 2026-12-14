// High-Speed Strix Halo (gfx1151) W8A16 Looped Qwen3.5-2B LM Engine
// - Pre-fused W8A16 per-row symmetric INT8 projections (qkvzba, qkv, gate_up)
// - Native BF16 activations (zero FP16 overflow), FP32 GDN recurrent states [16, 128, 128]
// - Full 32-visit (depth=2) / 24-visit (depth=1) / 40-visit (depth=3) HIP Graph capture
//   with device-resident token_id and position buffers (zero per-token host syncs!)

#include "halo_lm.h"
#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace halo_lm_ops {
void launch_w8a16_gemv(const int8_t* w, const float* scale, const hip_bfloat16* x,
                       hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, hipStream_t stream);
void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight, hip_bfloat16* y,
                    int rows, int cols, bool centered, hipStream_t stream);
void launch_swiglu(const hip_bfloat16* gate_up, hip_bfloat16* y, int rows, int width, hipStream_t stream);
void launch_gdn_recurrent(float* state, const float* q, const float* k, const float* v,
                          const float* g, const float* beta, const hip_bfloat16* z,
                          const hip_bfloat16* norm_weight, hip_bfloat16* out,
                          int heads, hipStream_t stream);
void launch_gqa_decode(const hip_bfloat16* q, const hip_bfloat16* gate,
                       const hip_bfloat16* key_cache, const hip_bfloat16* value_cache,
                       const int32_t* seq_len, float* partial_buf, hip_bfloat16* out,
                       int q_heads, int kv_heads, int max_seq, int head_dim, hipStream_t stream);
void launch_tied_vocab_gemv(const hip_bfloat16* weight, const hip_bfloat16* x,
                            float* logits, int rows, int cols, hipStream_t stream);
void launch_argmax(const float* values, int* result, int count, hipStream_t stream);
}  // namespace halo_lm_ops

namespace {

constexpr int kPhysLayers = 24;
constexpr int kHidden = 2048;
constexpr int kInter = 6144;
constexpr int kVocabFull = 280845;
constexpr int kQHeads = 8;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 256;
constexpr int kGdnHeads = 16;
constexpr int kGdnDim = 128;
constexpr int kConvK = 4;
constexpr float kRmsEps = 1.0e-6f;
constexpr float kRopeTheta = 10000000.0f;

__device__ __forceinline__ float bf16f(const hip_bfloat16 x) { return static_cast<float>(x); }

// Embedding lookup using device-resident token_id
__global__ void embed_lookup_kernel(const hip_bfloat16* __restrict__ table,
                                    const int32_t* __restrict__ token_id_dev,
                                    hip_bfloat16* __restrict__ out, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const int tid = *token_id_dev;
    out[c] = table[static_cast<size_t>(tid) * cols + c];
}

// Residual add: y[i] = y[i] + x[i]
__global__ void residual_add_kernel(hip_bfloat16* __restrict__ y,
                                    const hip_bfloat16* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hip_bfloat16(bf16f(y[i]) + bf16f(x[i]));
}

// Fast multi-block BF16 GEMV for loop projection: out_f32[row] = dot(P[row], x) * scale[row]
__global__ __launch_bounds__(128) void loop_proj_gemv_kernel(
    const hip_bfloat16* __restrict__ P, const hip_bfloat16* __restrict__ x,
    const float* __restrict__ scale, float* __restrict__ saved_write,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    float acc = 0.0f;
    const auto* wr = reinterpret_cast<const uint4*>(P + static_cast<size_t>(row) * cols);
    const auto* xv = reinterpret_cast<const uint4*>(x);
    for (int chunk = lane; chunk < cols / 8; chunk += 32) {
        const uint4 w4 = wr[chunk];
        const uint4 x4 = xv[chunk];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&w4);
        const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&x4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc += bf16f(wp[i]) * bf16f(xp[i]);
    }
    for (int d = 16; d; d >>= 1) acc += __shfl_xor(acc, d, 32);
    if (lane == 0) saved_write[row] = acc * scale[row];
}

// Orthogonal injection:
//   state = first_visit ? initial_state[*pos] : hidden
//   retained = state * decay
//   coeff = dot(retained, write) / (dot(write, write) + 1e-6)
//   out = (retained - coeff * write) + write
__global__ void ortho_inject_kernel(const hip_bfloat16* __restrict__ hidden,
                                    const float* __restrict__ initial_state,
                                    const float* __restrict__ decay,
                                    const float* __restrict__ write,
                                    const int32_t* __restrict__ pos_dev,
                                    int first_visit,
                                    hip_bfloat16* __restrict__ out,
                                    int width) {
    const int tid = threadIdx.x;
    const int pos = *pos_dev;
    float dot_rw = 0.0f;
    float dot_ww = 0.0f;
    for (int c = tid; c < width; c += blockDim.x) {
        const float st = first_visit ? initial_state[static_cast<size_t>(pos) * width + c] : bf16f(hidden[c]);
        const float r = st * decay[c];
        const float w = write[c];
        dot_rw += r * w;
        dot_ww += w * w;
    }
    __shared__ float red[512];
    red[tid] = dot_rw;
    red[tid + blockDim.x] = dot_ww;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
            red[tid + blockDim.x] += red[tid + blockDim.x + s];
        }
        __syncthreads();
    }
    const float coeff = red[0] / (red[blockDim.x] + 1.0e-6f);
    for (int c = tid; c < width; c += blockDim.x) {
        const float st = first_visit ? initial_state[static_cast<size_t>(pos) * width + c] : bf16f(hidden[c]);
        const float r = st * decay[c];
        const float w = write[c];
        out[c] = hip_bfloat16((r - coeff * w) + w);
    }
}

// Fused causal conv1d (K=4) + SiLU on BF16 qkv[6144] -> FP32 qkv_out[6144]
// Uses device-resident pos_dev for HIP Graph compatibility.
__global__ void conv1d_silu_bf16_kernel(const hip_bfloat16* __restrict__ qkv_in,
                                        const hip_bfloat16* __restrict__ weight,
                                        float* __restrict__ ring,
                                        const int32_t* __restrict__ pos_dev,
                                        float* __restrict__ qkv_out,
                                        int channels) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    const int pos = *pos_dev;
    const int write_slot = pos & 3;
    float* r = ring + static_cast<size_t>(ch) * 4;
    r[write_slot] = bf16f(qkv_in[ch]);

    const hip_bfloat16* w = weight + static_cast<size_t>(ch) * 4;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int slot = (pos + 1 + k) & 3;  // oldest (pos-3) .. newest (pos)
        acc += bf16f(w[k]) * r[slot];
    }
    qkv_out[ch] = acc / (1.0f + expf(-acc));
}

// Compute GDN g[16] and beta[16] from BF16 b[16] and a[16] slices of qkvzba
__global__ void gdn_params_bf16_kernel(const hip_bfloat16* __restrict__ b_bf16,
                                       const hip_bfloat16* __restrict__ a_bf16,
                                       const float* __restrict__ a_log,
                                       const float* __restrict__ dt_bias,
                                       float* __restrict__ g_out,
                                       float* __restrict__ beta_out,
                                       int heads) {
    const int h = threadIdx.x;
    if (h >= heads) return;
    const float x = bf16f(a_bf16[h]) + dt_bias[h];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_out[h] = -expf(a_log[h]) * sp;
    beta_out[h] = 1.0f / (1.0f + expf(-bf16f(b_bf16[h])));
}

// Split Qwen3.5 full-attention qkv_proj output [5120]:
//   q_and_gate [4096] = 8 heads * (q[256], gate[256]) interleaved per head!
//   k [512]           = 2 heads * 256
//   v [512]           = 2 heads * 256
// Applies centered RMSNorm (1 + weight) to q and k, partial RoPE (first 64 dims, theta=1e7),
// and writes k, v into KV cache at slot *pos_dev.
// Launch with grid = (8 + 2 = 10 blocks), block = 256 threads (1 thread per head_dim element).
__global__ void qkv_split_norm_rope_kv_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_dev,
    hip_bfloat16* __restrict__ q_out,     // [8, 256]
    hip_bfloat16* __restrict__ gate_out,  // [8, 256]
    hip_bfloat16* __restrict__ k_cache,   // [2, max_seq, 256]
    hip_bfloat16* __restrict__ v_cache,   // [2, max_seq, 256]
    int max_seq) {
    const int blk = blockIdx.x;  // 0..7 = Q heads, 8..9 = KV heads
    const int d = threadIdx.x;   // 0..255
    const int pos = *pos_dev;

    __shared__ float s_vec[256];
    __shared__ float s_sum[256];

    float val = 0.0f;
    const hip_bfloat16* norm_w = nullptr;
    if (blk < kQHeads) {
        const hip_bfloat16* src_q = qkv + blk * 512;
        val = bf16f(src_q[d]);
        gate_out[blk * 256 + d] = src_q[256 + d];
        norm_w = q_norm_w;
    } else {
        const int kvh = blk - kQHeads;
        val = bf16f(qkv[4096 + kvh * 256 + d]);
        // Store V directly into v_cache
        v_cache[(static_cast<size_t>(kvh) * max_seq + pos) * 256 + d] = qkv[4096 + 512 + kvh * 256 + d];
        norm_w = k_norm_w;
    }

    s_sum[d] = val * val;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (d < s) s_sum[d] += s_sum[d + s];
        __syncthreads();
    }
    const float inv = rsqrtf(s_sum[0] / 256.0f + kRmsEps);
    const float normed = (val * inv) * (1.0f + bf16f(norm_w[d]));
    s_vec[d] = normed;
    __syncthreads();

    float final_v = normed;
    if (d < 64) {
        const int pair = d & 31;
        const float freq = powf(kRopeTheta, -static_cast<float>(2 * pair) / 64.0f);
        const float ang = static_cast<float>(pos) * freq;
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float a = s_vec[pair];
        const float b = s_vec[pair + 32];
        final_v = (d < 32) ? (a * cs - b * sn) : (b * cs + a * sn);
    }

    if (blk < kQHeads) {
        q_out[blk * 256 + d] = hip_bfloat16(final_v);
    } else {
        const int kvh = blk - kQHeads;
        k_cache[(static_cast<size_t>(kvh) * max_seq + pos) * 256 + d] = hip_bfloat16(final_v);
    }
}

struct W8Linear {
    bool is_u4 = false;
    int8_t* qw = nullptr;      // W8A16: int8 [rows, cols]
    float* scale = nullptr;    // W8A16: f32  [rows]
    uint8_t* u4_qw = nullptr;  // U4A16: uint8 [rows, cols/2]
    __half* u4_sc = nullptr;   // U4A16: f16   [rows, cols/32]
    __half* u4_mn = nullptr;   // U4A16: f16   [rows, cols/32]
    int rows = 0;
    int cols = 0;
};

struct PhysLayerWeights {
    bool is_full_attn = false;
    hip_bfloat16* in_norm = nullptr;
    hip_bfloat16* post_norm = nullptr;

    // GDN
    W8Linear in_proj_qkvzba{};
    W8Linear out_proj{};
    hip_bfloat16* conv1d_w = nullptr;   // [6144, 4]
    float* a_log = nullptr;             // [16]
    float* dt_bias = nullptr;           // [16]
    hip_bfloat16* gdn_norm = nullptr;   // [128]

    // Full attention
    W8Linear qkv_proj{};
    W8Linear o_proj{};
    hip_bfloat16* q_norm = nullptr;     // [256]
    hip_bfloat16* k_norm = nullptr;     // [256]

    // MLP
    W8Linear gate_up_proj{};
    W8Linear down_proj{};
};

template <typename T>
T* upload_st(const HaloStFile& st, const std::string& name) {
    const HaloStTensorMeta* m = st.find(name);
    if (!m) {
        std::fprintf(stderr, "Missing LM tensor: %s\n", name.c_str());
        return nullptr;
    }
    const size_t bytes = m->off1 - m->off0;
    T* d_ptr = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_ptr, bytes));
    HALO_HIP_CHECK(hipMemcpy(d_ptr, st.data_base + m->off0, bytes, hipMemcpyHostToDevice));
    return d_ptr;
}

bool load_w8(const HaloStFile& st, const std::string& stem, W8Linear& lin) {
    const HaloStTensorMeta* mq = st.find(stem + ".qweight");
    if (!mq || mq->shape.size() != 2) {
        std::fprintf(stderr, "Missing linear qweight: %s\n", stem.c_str());
        return false;
    }
    const HaloStTensorMeta* msc = st.find(stem + ".scales");
    const HaloStTensorMeta* mmn = st.find(stem + ".mins");
    if (msc && mmn) {
        lin.is_u4 = true;
        lin.rows = static_cast<int>(mq->shape[0]);
        lin.cols = static_cast<int>(mq->shape[1]) * 2;
        lin.u4_qw = upload_st<uint8_t>(st, stem + ".qweight");
        lin.u4_sc = upload_st<__half>(st, stem + ".scales");
        lin.u4_mn = upload_st<__half>(st, stem + ".mins");
        return lin.u4_qw && lin.u4_sc && lin.u4_mn;
    }
    const HaloStTensorMeta* ms = st.find(stem + ".scale");
    if (!ms) {
        std::fprintf(stderr, "Missing W8 scale: %s\n", stem.c_str());
        return false;
    }
    lin.is_u4 = false;
    lin.rows = static_cast<int>(mq->shape[0]);
    lin.cols = static_cast<int>(mq->shape[1]);
    lin.qw = upload_st<int8_t>(st, stem + ".qweight");
    lin.scale = upload_st<float>(st, stem + ".scale");
    return lin.qw && lin.scale;
}

void free_w8(W8Linear& l) {
    if (l.qw) hipFree(l.qw);
    if (l.scale) hipFree(l.scale);
    if (l.u4_qw) hipFree(l.u4_qw);
    if (l.u4_sc) hipFree(l.u4_sc);
    if (l.u4_mn) hipFree(l.u4_mn);
    l = {};
}

inline void run_linear(const W8Linear& l, const hip_bfloat16* x, hip_bfloat16* y, hipStream_t stream) {
    if (l.is_u4) {
        halo_lm_ops::launch_u4a16_g32_gemv(l.u4_qw, l.u4_sc, l.u4_mn, x, y, l.rows, l.cols, stream);
    } else {
        halo_lm_ops::launch_w8a16_gemv(l.qw, l.scale, x, y, l.rows, l.cols, stream);
    }
}

}  // namespace

struct HaloLmEngine {
    hipStream_t stream = nullptr;
    int depth = 2;
    int max_seq = 4096;
    int vocab_start = 0;
    int vocab_size = kVocabFull;
    std::string last_error;

    std::vector<int> layout;          // physical layer index per logical visit
    std::vector<int> slot_to_gdn;     // logical visit -> gdn state index (-1 if full attn)
    std::vector<int> slot_to_kv;      // logical visit -> kv cache index (-1 if gdn)
    int n_gdn_slots = 0;
    int n_kv_slots = 0;

    // Weights
    hip_bfloat16* embed_tokens = nullptr;  // [280845, 2048]
    hip_bfloat16* final_norm = nullptr;    // [2048]
    hip_bfloat16* loop_proj = nullptr;     // [2048, 2048]
    float* loop_scale = nullptr;           // [2048]
    float* loop_decay = nullptr;           // [2048]
    float* loop_init_state = nullptr;      // [max_seq, 2048] FP32
    PhysLayerWeights layers[kPhysLayers]{};

    // Logical recurrent states & KV caches
    std::vector<float*> gdn_states;        // each [16, 128, 128] FP32
    std::vector<float*> conv_rings;        // each [6144, 4] FP32
    std::vector<hip_bfloat16*> k_caches;   // each [2, max_seq, 256] BF16
    std::vector<hip_bfloat16*> v_caches;   // each [2, max_seq, 256] BF16

    // Reusable single-token activations
    hip_bfloat16* d_hidden = nullptr;      // [2048]
    hip_bfloat16* d_norm = nullptr;        // [2048]
    hip_bfloat16* d_proj_big = nullptr;    // [12288] (holds qkvzba[8224], qkv[5120], or gate_up[12288])
    hip_bfloat16* d_mlp_mid = nullptr;     // [6144]
    hip_bfloat16* d_attn_out = nullptr;    // [2048]
    hip_bfloat16* d_q = nullptr;           // [8, 256]
    hip_bfloat16* d_gate = nullptr;        // [8, 256]
    float* d_qkv_conv = nullptr;           // [6144]
    float* d_g = nullptr;                  // [16]
    float* d_beta = nullptr;               // [16]
    float* d_loop_write = nullptr;         // [2048]
    float* d_gqa_partial = nullptr;        // [8 * 16 * 258] Split-K FlashDecoding scratch
    float* d_logits = nullptr;             // [vocab_size]
    int32_t* d_argmax = nullptr;           // [1]
    int32_t* d_tok_in = nullptr;           // [1]
    int32_t* d_pos_in = nullptr;           // [1]
    int32_t* d_seq_len = nullptr;          // [1] (= *d_pos_in + 1)

    // Captured HIP Graph for decode step
    bool graph_captured = false;
    hipGraph_t decode_graph = nullptr;
    hipGraphExec_t decode_exec = nullptr;

    void clear_caches() {
        for (float* p : gdn_states) {
            HALO_HIP_CHECK(hipMemsetAsync(p, 0, kGdnHeads * kGdnDim * kGdnDim * sizeof(float), stream));
        }
        for (float* p : conv_rings) {
            HALO_HIP_CHECK(hipMemsetAsync(p, 0, 6144 * kConvK * sizeof(float), stream));
        }
    }

    // Enqueue the entire 32-visit (or 24/40-visit) looped decode step onto `stream`.
    // Reads token_id from `tok_ptr`, position from `pos_ptr`, and seq_len (= pos+1) from `seq_ptr`.
    void enqueue_step(const int32_t* tok_ptr, const int32_t* pos_ptr, const int32_t* seq_ptr) {
        embed_lookup_kernel<<<(kHidden + 255) / 256, 256, 0, stream>>>(embed_tokens, tok_ptr, d_hidden, kHidden);

        int core_visit = 0;
        for (size_t li = 0; li < layout.size(); ++li) {
            const int phys = layout[li];
            const PhysLayerWeights& lw = layers[phys];

            // Loop boundary before physical layer 8
            if (phys == 8) {
                const bool first = (core_visit == 0);
                if (first) {
                    loop_proj_gemv_kernel<<<(kHidden + 3) / 4, 128, 0, stream>>>(
                        loop_proj, d_hidden, loop_scale, d_loop_write, kHidden, kHidden);
                }
                ortho_inject_kernel<<<1, 256, 0, stream>>>(
                    d_hidden, loop_init_state, loop_decay, d_loop_write, pos_ptr,
                    first ? 1 : 0, d_hidden, kHidden);
                ++core_visit;
            }

            // 1. Input RMSNorm (centered: 1 + weight)
            halo_lm_ops::launch_rmsnorm(d_hidden, lw.in_norm, d_norm, 1, kHidden, true, stream);

            // 2. Attention / Gated DeltaNet
            if (lw.is_full_attn) {
                const int kvs = slot_to_kv[li];
                run_linear(lw.qkv_proj, d_norm, d_proj_big, stream);
                qkv_split_norm_rope_kv_kernel<<<kQHeads + kKvHeads, kHeadDim, 0, stream>>>(
                    d_proj_big, lw.q_norm, lw.k_norm, pos_ptr,
                    d_q, d_gate, k_caches[kvs], v_caches[kvs], max_seq);
                halo_lm_ops::launch_gqa_decode(d_q, d_gate, k_caches[kvs], v_caches[kvs],
                                               seq_ptr, d_gqa_partial, d_attn_out,
                                               kQHeads, kKvHeads, max_seq, kHeadDim, stream);
                run_linear(lw.o_proj, d_attn_out, d_norm, stream);
            } else {
                const int gdns = slot_to_gdn[li];
                run_linear(lw.in_proj_qkvzba, d_norm, d_proj_big, stream);
                conv1d_silu_bf16_kernel<<<(6144 + 255) / 256, 256, 0, stream>>>(
                    d_proj_big, lw.conv1d_w, conv_rings[gdns], pos_ptr, d_qkv_conv, 6144);
                gdn_params_bf16_kernel<<<1, kGdnHeads, 0, stream>>>(
                    d_proj_big + 6144 + 2048, d_proj_big + 6144 + 2048 + 16,
                    lw.a_log, lw.dt_bias, d_g, d_beta, kGdnHeads);
                halo_lm_ops::launch_gdn_recurrent(
                    gdn_states[gdns],
                    d_qkv_conv,           // q [2048]
                    d_qkv_conv + 2048,    // k [2048]
                    d_qkv_conv + 4096,    // v [2048]
                    d_g, d_beta,
                    d_proj_big + 6144,    // z [2048]
                    lw.gdn_norm,
                    d_attn_out,
                    kGdnHeads, stream);
                run_linear(lw.out_proj, d_attn_out, d_norm, stream);
            }
            residual_add_kernel<<<(kHidden + 255) / 256, 256, 0, stream>>>(d_hidden, d_norm, kHidden);

            // 3. Post-attention RMSNorm + SwiGLU MLP
            halo_lm_ops::launch_rmsnorm(d_hidden, lw.post_norm, d_norm, 1, kHidden, true, stream);
            run_linear(lw.gate_up_proj, d_norm, d_proj_big, stream);
            halo_lm_ops::launch_swiglu(d_proj_big, d_mlp_mid, 1, kInter, stream);
            run_linear(lw.down_proj, d_mlp_mid, d_norm, stream);
            residual_add_kernel<<<(kHidden + 255) / 256, 256, 0, stream>>>(d_hidden, d_norm, kHidden);
        }

        // Final norm + tied LM head (full or sliced music vocab) + device argmax
        halo_lm_ops::launch_rmsnorm(d_hidden, final_norm, d_norm, 1, kHidden, true, stream);
        const hip_bfloat16* head_w = embed_tokens + static_cast<size_t>(vocab_start) * kHidden;
        halo_lm_ops::launch_tied_vocab_gemv(head_w, d_norm, d_logits, vocab_size, kHidden, stream);
        halo_lm_ops::launch_argmax(d_logits, d_argmax, vocab_size, stream);
    }
};

extern "C" {

HaloLmEngine* halo_lm_create(const HaloLmConfig* config) {
    if (!config || !config->weights_path) return nullptr;
    HaloStFile st;
    if (!st.open_file(config->weights_path)) return nullptr;

    auto* e = new HaloLmEngine();
    e->depth = (config->depth >= 1 && config->depth <= 3) ? config->depth : 2;
    e->max_seq = (config->max_seq_len > 0) ? config->max_seq_len : 4096;
    if (config->music_vocab_start >= 0 && config->music_vocab_size > 0) {
        e->vocab_start = config->music_vocab_start;
        e->vocab_size = config->music_vocab_size;
    } else {
        e->vocab_start = 0;
        e->vocab_size = kVocabFull;
    }

    HALO_HIP_CHECK(hipStreamCreate(&e->stream));

    // Build logical layer layout: prelude (0..7), core (8..15)*depth, coda (16..23)
    for (int i = 0; i < 8; ++i) e->layout.push_back(i);
    for (int d = 0; d < e->depth; ++d) {
        for (int i = 8; i < 16; ++i) e->layout.push_back(i);
    }
    for (int i = 16; i < 24; ++i) e->layout.push_back(i);

    for (int phys : e->layout) {
        const bool is_full = ((phys + 1) % 4 == 0);
        if (is_full) {
            e->slot_to_kv.push_back(e->n_kv_slots++);
            e->slot_to_gdn.push_back(-1);
        } else {
            e->slot_to_gdn.push_back(e->n_gdn_slots++);
            e->slot_to_kv.push_back(-1);
        }
    }

    // Upload global weights
    e->embed_tokens = upload_st<hip_bfloat16>(st, "embed_tokens.weight");
    e->final_norm = upload_st<hip_bfloat16>(st, "norm.weight");
    e->loop_proj = upload_st<hip_bfloat16>(st, "loop.projection.weight");
    e->loop_scale = upload_st<float>(st, "loop.scale");
    e->loop_decay = upload_st<float>(st, "loop.decay");
    bool ok = e->embed_tokens && e->final_norm && e->loop_proj && e->loop_scale && e->loop_decay;

    // Upload 24 physical layers
    for (int p = 0; p < kPhysLayers && ok; ++p) {
        PhysLayerWeights& lw = e->layers[p];
        lw.is_full_attn = ((p + 1) % 4 == 0);
        const std::string pfx = "layers." + std::to_string(p) + ".";
        lw.in_norm = upload_st<hip_bfloat16>(st, pfx + "input_layernorm.weight");
        lw.post_norm = upload_st<hip_bfloat16>(st, pfx + "post_attention_layernorm.weight");
        ok = ok && lw.in_norm && lw.post_norm;
        if (lw.is_full_attn) {
            ok = ok && load_w8(st, pfx + "self_attn.qkv_proj", lw.qkv_proj);
            ok = ok && load_w8(st, pfx + "self_attn.o_proj", lw.o_proj);
            lw.q_norm = upload_st<hip_bfloat16>(st, pfx + "self_attn.q_norm.weight");
            lw.k_norm = upload_st<hip_bfloat16>(st, pfx + "self_attn.k_norm.weight");
            ok = ok && lw.q_norm && lw.k_norm;
        } else {
            ok = ok && load_w8(st, pfx + "linear_attn.in_proj_qkvzba", lw.in_proj_qkvzba);
            ok = ok && load_w8(st, pfx + "linear_attn.out_proj", lw.out_proj);
            lw.conv1d_w = upload_st<hip_bfloat16>(st, pfx + "linear_attn.conv1d.weight");
            lw.a_log = upload_st<float>(st, pfx + "linear_attn.A_log");
            lw.dt_bias = upload_st<float>(st, pfx + "linear_attn.dt_bias");
            lw.gdn_norm = upload_st<hip_bfloat16>(st, pfx + "linear_attn.norm.weight");
            ok = ok && lw.conv1d_w && lw.a_log && lw.dt_bias && lw.gdn_norm;
        }
        ok = ok && load_w8(st, pfx + "mlp.gate_up_proj", lw.gate_up_proj);
        ok = ok && load_w8(st, pfx + "mlp.down_proj", lw.down_proj);
    }

    if (!ok) {
        e->last_error = "failed loading LM safetensors weights";
        halo_lm_destroy(e);
        return nullptr;
    }

    // Allocate loop initial_state [max_seq, 2048] FP32 (zero-init; caller can load exact table via helper or env)
    HALO_HIP_CHECK(hipMalloc(&e->loop_init_state, static_cast<size_t>(e->max_seq) * kHidden * sizeof(float)));
    const char* init_path = std::getenv("HALO_LOOP_INIT_STATE");
    if (init_path && init_path[0] != '\0') {
        FILE* f = std::fopen(init_path, "rb");
        if (f) {
            std::vector<float> buf(static_cast<size_t>(e->max_seq) * kHidden, 0.0f);
            const size_t got = std::fread(buf.data(), sizeof(float), buf.size(), f);
            std::fclose(f);
            if (got > 0) {
                HALO_HIP_CHECK(hipMemcpy(e->loop_init_state, buf.data(),
                                         got * sizeof(float), hipMemcpyHostToDevice));
            }
        }
    } else {
        HALO_HIP_CHECK(hipMemset(e->loop_init_state, 0, static_cast<size_t>(e->max_seq) * kHidden * sizeof(float)));
    }

    // Allocate GDN states, conv rings, KV caches
    e->gdn_states.resize(e->n_gdn_slots, nullptr);
    e->conv_rings.resize(e->n_gdn_slots, nullptr);
    for (int i = 0; i < e->n_gdn_slots; ++i) {
        HALO_HIP_CHECK(hipMalloc(&e->gdn_states[i], kGdnHeads * kGdnDim * kGdnDim * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&e->conv_rings[i], 6144 * kConvK * sizeof(float)));
    }
    e->k_caches.resize(e->n_kv_slots, nullptr);
    e->v_caches.resize(e->n_kv_slots, nullptr);
    for (int i = 0; i < e->n_kv_slots; ++i) {
        const size_t kv_bytes = static_cast<size_t>(kKvHeads) * e->max_seq * kHeadDim * sizeof(hip_bfloat16);
        HALO_HIP_CHECK(hipMalloc(&e->k_caches[i], kv_bytes));
        HALO_HIP_CHECK(hipMalloc(&e->v_caches[i], kv_bytes));
    }

    // Allocate scratch buffers
    HALO_HIP_CHECK(hipMalloc(&e->d_hidden, kHidden * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMalloc(&e->d_norm, kHidden * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMalloc(&e->d_proj_big, 12288 * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMalloc(&e->d_mlp_mid, kInter * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMalloc(&e->d_attn_out, kHidden * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMalloc(&e->d_q, kQHeads * kHeadDim * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMalloc(&e->d_gate, kQHeads * kHeadDim * sizeof(hip_bfloat16)));
    HALO_HIP_CHECK(hipMalloc(&e->d_qkv_conv, 6144 * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&e->d_g, kGdnHeads * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&e->d_beta, kGdnHeads * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&e->d_loop_write, kHidden * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&e->d_gqa_partial, kQHeads * 16 * 258 * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&e->d_logits, static_cast<size_t>(kVocabFull) * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&e->d_argmax, sizeof(int32_t)));
    HALO_HIP_CHECK(hipMalloc(&e->d_tok_in, sizeof(int32_t)));
    HALO_HIP_CHECK(hipMalloc(&e->d_pos_in, sizeof(int32_t)));
    HALO_HIP_CHECK(hipMalloc(&e->d_seq_len, sizeof(int32_t)));

    e->clear_caches();
    HALO_HIP_CHECK(hipStreamSynchronize(e->stream));
    return e;
}

void halo_lm_destroy(HaloLmEngine* e) {
    if (!e) return;
    if (e->decode_exec) hipGraphExecDestroy(e->decode_exec);
    if (e->decode_graph) hipGraphDestroy(e->decode_graph);
    if (e->embed_tokens) hipFree(e->embed_tokens);
    if (e->final_norm) hipFree(e->final_norm);
    if (e->loop_proj) hipFree(e->loop_proj);
    if (e->loop_scale) hipFree(e->loop_scale);
    if (e->loop_decay) hipFree(e->loop_decay);
    if (e->loop_init_state) hipFree(e->loop_init_state);
    for (int p = 0; p < kPhysLayers; ++p) {
        auto& lw = e->layers[p];
        if (lw.in_norm) hipFree(lw.in_norm);
        if (lw.post_norm) hipFree(lw.post_norm);
        free_w8(lw.in_proj_qkvzba);
        free_w8(lw.out_proj);
        if (lw.conv1d_w) hipFree(lw.conv1d_w);
        if (lw.a_log) hipFree(lw.a_log);
        if (lw.dt_bias) hipFree(lw.dt_bias);
        if (lw.gdn_norm) hipFree(lw.gdn_norm);
        free_w8(lw.qkv_proj);
        free_w8(lw.o_proj);
        if (lw.q_norm) hipFree(lw.q_norm);
        if (lw.k_norm) hipFree(lw.k_norm);
        free_w8(lw.gate_up_proj);
        free_w8(lw.down_proj);
    }
    for (float* p : e->gdn_states) if (p) hipFree(p);
    for (float* p : e->conv_rings) if (p) hipFree(p);
    for (auto* p : e->k_caches) if (p) hipFree(p);
    for (auto* p : e->v_caches) if (p) hipFree(p);
    if (e->d_hidden) hipFree(e->d_hidden);
    if (e->d_norm) hipFree(e->d_norm);
    if (e->d_proj_big) hipFree(e->d_proj_big);
    if (e->d_mlp_mid) hipFree(e->d_mlp_mid);
    if (e->d_attn_out) hipFree(e->d_attn_out);
    if (e->d_q) hipFree(e->d_q);
    if (e->d_gate) hipFree(e->d_gate);
    if (e->d_qkv_conv) hipFree(e->d_qkv_conv);
    if (e->d_g) hipFree(e->d_g);
    if (e->d_beta) hipFree(e->d_beta);
    if (e->d_loop_write) hipFree(e->d_loop_write);
    if (e->d_gqa_partial) hipFree(e->d_gqa_partial);
    if (e->d_logits) hipFree(e->d_logits);
    if (e->d_argmax) hipFree(e->d_argmax);
    if (e->d_tok_in) hipFree(e->d_tok_in);
    if (e->d_pos_in) hipFree(e->d_pos_in);
    if (e->d_seq_len) hipFree(e->d_seq_len);
    if (e->stream) hipStreamDestroy(e->stream);
    delete e;
}

int halo_lm_capture_decode_graph(HaloLmEngine* e) {
    if (!e) return -1;
    if (e->decode_exec) { hipGraphExecDestroy(e->decode_exec); e->decode_exec = nullptr; }
    if (e->decode_graph) { hipGraphDestroy(e->decode_graph); e->decode_graph = nullptr; }

    HALO_HIP_CHECK(hipStreamSynchronize(e->stream));
    HALO_HIP_CHECK(hipStreamBeginCapture(e->stream, hipStreamCaptureModeGlobal));
    e->enqueue_step(e->d_tok_in, e->d_pos_in, e->d_seq_len);
    HALO_HIP_CHECK(hipStreamEndCapture(e->stream, &e->decode_graph));
    HALO_HIP_CHECK(hipGraphInstantiate(&e->decode_exec, e->decode_graph, nullptr, nullptr, 0));
    e->graph_captured = true;
    return 0;
}

int halo_lm_decode_step(HaloLmEngine* e, int32_t token_id, int position, HaloLmResult* result) {
    if (!e || position < 0 || position >= e->max_seq) return -1;
    const int32_t pos = position;
    const int32_t seq = position + 1;
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_tok_in, &token_id, sizeof(int32_t), hipMemcpyHostToDevice, e->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_pos_in, &pos, sizeof(int32_t), hipMemcpyHostToDevice, e->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_seq_len, &seq, sizeof(int32_t), hipMemcpyHostToDevice, e->stream));

    if (e->graph_captured && e->decode_exec) {
        HALO_HIP_CHECK(hipGraphLaunch(e->decode_exec, e->stream));
    } else {
        e->enqueue_step(e->d_tok_in, e->d_pos_in, e->d_seq_len);
    }

    int32_t argmax_local = 0;
    HALO_HIP_CHECK(hipMemcpyAsync(&argmax_local, e->d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, e->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(e->stream));

    if (result) {
        result->logits = e->d_logits;
        result->vocab_size = e->vocab_size;
        result->vocab_start = e->vocab_start;
        result->argmax_token = e->vocab_start + argmax_local;
    }
    return 0;
}

int halo_lm_decode_step_device(HaloLmEngine* e, const int32_t* token_id_device,
                               const int32_t* position_device, HaloLmResult* result) {
    if (!e || !token_id_device || !position_device) return -1;
    int32_t tok = 0, pos = 0;
    HALO_HIP_CHECK(hipMemcpyAsync(&tok, token_id_device, sizeof(int32_t), hipMemcpyDeviceToHost, e->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(&pos, position_device, sizeof(int32_t), hipMemcpyDeviceToHost, e->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(e->stream));
    return halo_lm_decode_step(e, tok, pos, result);
}

int halo_lm_prefill(HaloLmEngine* e, const int32_t* token_ids, int length, HaloLmResult* result) {
    if (!e || !token_ids || length <= 0 || length > e->max_seq) return -1;
    e->clear_caches();
    HaloLmResult last{};
    for (int i = 0; i < length; ++i) {
        if (halo_lm_decode_step(e, token_ids[i], i, &last) != 0) return -1;
    }
    if (result) *result = last;
    return 0;
}

const char* halo_lm_last_error(const HaloLmEngine* e) {
    return e ? e->last_error.c_str() : "null engine";
}

int halo_lm_set_vocab_range(HaloLmEngine* e, int vocab_start, int vocab_size) {
    if (!e) return -1;
    if (vocab_start < 0 || vocab_size <= 0) {
        e->vocab_start = 0;
        e->vocab_size = kVocabFull;
    } else if (vocab_start + vocab_size <= kVocabFull) {
        e->vocab_start = vocab_start;
        e->vocab_size = vocab_size;
    } else {
        e->last_error = "vocab range out of bounds";
        return -1;
    }
    if (e->decode_exec) { hipGraphExecDestroy(e->decode_exec); e->decode_exec = nullptr; }
    if (e->decode_graph) { hipGraphDestroy(e->decode_graph); e->decode_graph = nullptr; }
    e->graph_captured = false;
    return 0;
}

int halo_lm_copy_logits(HaloLmEngine* e, float* host_out, int max_count) {
    if (!e || !host_out || max_count < e->vocab_size) return -1;
    HALO_HIP_CHECK(hipMemcpyAsync(host_out, e->d_logits,
                                  static_cast<size_t>(e->vocab_size) * sizeof(float),
                                  hipMemcpyDeviceToHost, e->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(e->stream));
    return e->vocab_size;
}

}  // extern "C"
