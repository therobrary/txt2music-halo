// YuE2-3B MoT (AR + NAR) HIP Inference Engine for Strix Halo (gfx1151)
// - AR: 28-layer Qwen3-style causal decoder (H=2048, 16Q/8KV, head_dim=128, FFN=6144, QK-RMSNorm, RoPE 1e6)
//       Auto-dispatches W8A16 (HP) or U4A16 g=32 (Max-Speed) using lm_ops.hip GEMV + HIP Graph decode!
// - NAR: 28-layer flow-matching velocity transformer (native BF16 hipBLASLt GEMMs, frozen AR KV cache,
//        hybrid bidirectional FlashAttention over [K_ar | K_nar], midpoint ODE solver).

#include "halo_yue2.h"
#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Reuse tuned GEMV / dequant kernels from lm_ops.hip (namespace halo_lm_ops)
namespace halo_lm_ops {
void launch_w8a16_gemv(const int8_t* w, const float* scale, const hip_bfloat16* x,
                       hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, hipStream_t stream);
void launch_w8a16_dequant(const int8_t* w, const float* scale, hip_bfloat16* out,
                          size_t count, int cols, hipStream_t stream);
} // namespace halo_lm_ops
using halo_lm_ops::launch_w8a16_gemv;
using halo_lm_ops::launch_u4a16_g32_gemv;
using halo_lm_ops::launch_w8a16_dequant;

#define Y2_HIP_CHECK(call)                                                      \
    do {                                                                        \
        hipError_t _e = (call);                                                 \
        if (_e != hipSuccess) {                                                 \
            std::fprintf(stderr, "[yue2] HIP error %s at %s:%d\n",              \
                         hipGetErrorString(_e), __FILE__, __LINE__);            \
            return -1;                                                          \
        }                                                                       \
    } while (0)

#define Y2_LT_CHECK(call)                                                       \
    do {                                                                        \
        hipblasStatus_t _s = (call);                                            \
        if (_s != HIPBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "[yue2] hipBLASLt error %d at %s:%d\n",        \
                         (int)_s, __FILE__, __LINE__);                          \
            return -1;                                                          \
        }                                                                       \
    } while (0)

namespace {

constexpr int kLayers = 28;
constexpr int kHidden = 2048;
constexpr int kQHeads = 16;
constexpr int kKVHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQDim = kQHeads * kHeadDim;      // 2048
constexpr int kKVDim = kKVHeads * kHeadDim;    // 1024
constexpr int kQKVDim = kQDim + 2 * kKVDim;    // 4096
constexpr int kFfn = 6144;
constexpr int kGateUpDim = 2 * kFfn;           // 12288
constexpr int kVocab = 184704;
constexpr int kLatentDim = 64;
constexpr int kTimeFreq = 256;
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeBase = 1000000.0f;

// ── Kernels ───────────────────────────────────────────────────────────────

__global__ void y2_u4a16_dequant_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    hip_bfloat16* __restrict__ out,
    int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    int r = (int)(idx / cols);
    int c = (int)(idx % cols);
    uint8_t byte = qw[(size_t)r * (cols / 2) + (c >> 1)];
    int q = (c & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
    int g = c >> 5;
    int ng = cols >> 5;
    float sc = __half2float(scales[(size_t)r * ng + g]);
    float mn = __half2float(mins[(size_t)r * ng + g]);
    out[idx] = hip_bfloat16(mn + sc * (float)q);
}

// Uncentered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * weight
__global__ void y2_rmsnorm_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w,
    hip_bfloat16* __restrict__ y,
    int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const hip_bfloat16* xr = x + (size_t)r * dim;
    hip_bfloat16* yr = y + (size_t)r * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = static_cast<float>(xr[i]);
        ss += v * v;
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    // Single-warp-safe reduction in y2_rmsnorm_kernel & y2_qkv_qknorm_rope_kernel:
    // Ensure smem[threadIdx.x] is NOT overwritten before all threads finish reading smem[0]!
    float inv = rsqrtf(smem[0] / (float)dim + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = static_cast<float>(xr[i]) * inv * static_cast<float>(w[i]);
        yr[i] = hip_bfloat16(v);
    }
}

// Split fused QKV [T, 4096] -> Q [T, 16, 128], K [T, 8, 128], V [T, 8, 128]
// Applies per-head uncentered RMSNorm to Q & K, then full RoPE (half=64, base=1e6) at pos = pos_base + t
__global__ void y2_qkv_qknorm_rope_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_out,
    hip_bfloat16* __restrict__ v_out,
    int T, int pos_base, const int32_t* __restrict__ d_pos_override) {
    // One block per (t, head_idx) where head_idx in [0..31]: 0..15=Q, 16..23=K, 24..31=V
    int t = blockIdx.y;
    int h = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127 (blockDim.x = 128)
    const hip_bfloat16* row = qkv + (size_t)t * kQKVDim;

    if (h >= 24) {
        int vh = h - 24;
        v_out[((size_t)t * kKVHeads + vh) * kHeadDim + tid] = row[kQDim + kKVDim + vh * kHeadDim + tid];
        return;
    }

    bool is_q = (h < 16);
    const hip_bfloat16* src = is_q ? (row + h * kHeadDim) : (row + kQDim + (h - 16) * kHeadDim);
    const hip_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    float v = static_cast<float>(src[tid]);
    __shared__ float smem[128];
    smem[tid] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)kHeadDim + kRmsEps);
    __syncthreads();
    float normed = v * inv * static_cast<float>(nw[tid]);
    smem[tid] = normed;
    __syncthreads();

    int pos = d_pos_override ? (*d_pos_override + t) : (pos_base + t);
    int j = tid & 63;
    float inv_freq = powf(kRopeBase, -2.0f * (float)j / (float)kHeadDim);
    float ang = (float)pos * inv_freq;
    float c = cosf(ang), s = sinf(ang);
    float x1 = smem[j], x2 = smem[j + 64];
    float out_v = (tid < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    if (is_q) {
        q_out[((size_t)t * kQHeads + h) * kHeadDim + tid] = hip_bfloat16(out_v);
    } else {
        k_out[((size_t)t * kKVHeads + (h - 16)) * kHeadDim + tid] = hip_bfloat16(out_v);
    }
}

// Single-token KV cache write at *d_pos (for HIP Graph decode)
__global__ void y2_kv_write_one_kernel(
    const hip_bfloat16* __restrict__ k_in,
    const hip_bfloat16* __restrict__ v_in,
    hip_bfloat16* __restrict__ k_cache,
    hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kKVDim) return;
    int p = *d_pos;
    k_cache[(size_t)p * kKVDim + i] = k_in[i];
    v_cache[(size_t)p * kKVDim + i] = v_in[i];
}

// Ultra-fast Wave32 Split-K GQA decode (ZERO __syncthreads() in KV loop!):
// 16Q heads x 32 splits = 512 wave32 blocks across 40 CUs -> full LPDDR5X latency hiding!
// Each wave32 (32 threads) holds 4 bf16 head_dim elems/lane via coalesced 64-bit loads.
constexpr int kGqaSplits = 32;

__global__ __launch_bounds__(32) void y2_gqa_decode_splitk_s1(
    const hip_bfloat16* __restrict__ q,       // [16, 128]
    const hip_bfloat16* __restrict__ k_cache, // [max_ctx, 8, 128]
    const hip_bfloat16* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ part_o,               // [16, kGqaSplits, 128]
    float* __restrict__ part_m,               // [16, kGqaSplits]
    float* __restrict__ part_l,               // [16, kGqaSplits]
    const int32_t* __restrict__ d_pos) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int kvh = qh >> 1;
    int lane = threadIdx.x; // 0..31 -> handles dims [lane*4 .. lane*4+3]
    int d4 = lane * 4;
    int seq_len = (*d_pos) + 1;
    int chunk = (seq_len + kGqaSplits - 1) / kGqaSplits;
    int t0 = sp * chunk;
    int t1 = min(seq_len, t0 + chunk);
    float* po = part_o + (qh * kGqaSplits + sp) * kHeadDim + d4;
    if (t0 >= t1) {
        if (lane == 0) {
            part_m[qh * kGqaSplits + sp] = -1e30f;
            part_l[qh * kGqaSplits + sp] = 0.0f;
        }
        po[0] = 0.0f; po[1] = 0.0f; po[2] = 0.0f; po[3] = 0.0f;
        return;
    }

    const float scale = 0.08838834764831845f;
    union { uint64_t u; hip_bfloat16 b[4]; } qu, ku, vu;
    qu.u = *reinterpret_cast<const uint64_t*>(q + qh * kHeadDim + d4);
    float q0 = static_cast<float>(qu.b[0]) * scale;
    float q1 = static_cast<float>(qu.b[1]) * scale;
    float q2 = static_cast<float>(qu.b[2]) * scale;
    float q3 = static_cast<float>(qu.b[3]) * scale;

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t kv_stride = (size_t)kKVHeads * kHeadDim;
    const hip_bfloat16* k_base = k_cache + (size_t)kvh * kHeadDim + d4;
    const hip_bfloat16* v_base = v_cache + (size_t)kvh * kHeadDim + d4;

    for (int t = t0; t < t1; ++t) {
        ku.u = *reinterpret_cast<const uint64_t*>(k_base + (size_t)t * kv_stride);
        vu.u = *reinterpret_cast<const uint64_t*>(v_base + (size_t)t * kv_stride);
        float score = q0 * static_cast<float>(ku.b[0])
                    + q1 * static_cast<float>(ku.b[1])
                    + q2 * static_cast<float>(ku.b[2])
                    + q3 * static_cast<float>(ku.b[3]);
        for (int off = 16; off > 0; off >>= 1) score += __shfl_xor(score, off, 32);
        if (t == t0) {
            m = score;
            l = 1.0f;
            a0 = static_cast<float>(vu.b[0]);
            a1 = static_cast<float>(vu.b[1]);
            a2 = static_cast<float>(vu.b[2]);
            a3 = static_cast<float>(vu.b[3]);
        } else {
            float m_new = fmaxf(m, score);
            float alpha = expf(m - m_new);
            float p = expf(score - m_new);
            l = l * alpha + p;
            a0 = a0 * alpha + p * static_cast<float>(vu.b[0]);
            a1 = a1 * alpha + p * static_cast<float>(vu.b[1]);
            a2 = a2 * alpha + p * static_cast<float>(vu.b[2]);
            a3 = a3 * alpha + p * static_cast<float>(vu.b[3]);
            m = m_new;
        }
    }
    if (lane == 0) {
        part_m[qh * kGqaSplits + sp] = m;
        part_l[qh * kGqaSplits + sp] = l;
    }
    po[0] = a0; po[1] = a1; po[2] = a2; po[3] = a3;
}

__global__ __launch_bounds__(128) void y2_gqa_decode_splitk_s2(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    hip_bfloat16* __restrict__ out) {
    int qh = blockIdx.x;
    int d = threadIdx.x;
    float m_max = -1e30f;
    for (int sp = 0; sp < kGqaSplits; ++sp) {
        float lp = part_l[qh * kGqaSplits + sp];
        if (lp > 0.0f) m_max = fmaxf(m_max, part_m[qh * kGqaSplits + sp]);
    }
    float l_tot = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < kGqaSplits; ++sp) {
        float lp = part_l[qh * kGqaSplits + sp];
        if (lp > 0.0f) {
            float w = expf(part_m[qh * kGqaSplits + sp] - m_max);
            l_tot += lp * w;
            acc += part_o[(qh * kGqaSplits + sp) * kHeadDim + d] * w;
        }
    }
    out[qh * kHeadDim + d] = hip_bfloat16(acc / (l_tot + 1e-9f));
}

// Fast Tiled FlashAttention for gfx1151 (BF16 WMMA / LDS-cached K,V tiles):
// Block = 128 threads = 4 wave32s, handling BQ = 4 query rows simultaneously!
// Each KV tile of BK = 16 keys is loaded ONCE into LDS [16, 128] (4 KiB K + 4 KiB V = 8 KiB LDS),
// reused across all 4 query rows in registers -> 4x less K/V LPDDR5X traffic + 16x fewer barriers!
constexpr int kFaBQ = 4;
constexpr int kFaBK = 16;

__global__ __launch_bounds__(128) void y2_flash_attn_kernel(
    const hip_bfloat16* __restrict__ Q,      // [S_q, 16, 128]
    const hip_bfloat16* __restrict__ K_ar,   // [S_ar, 8, 128]
    const hip_bfloat16* __restrict__ V_ar,   // [S_ar, 8, 128]
    const hip_bfloat16* __restrict__ K_cur,  // [S_cur, 8, 128]
    const hip_bfloat16* __restrict__ V_cur,  // [S_cur, 8, 128]
    hip_bfloat16* __restrict__ O,            // [S_q, 16, 128]
    int S_q, int S_ar, int S_cur, int is_causal) {
    // Grid: ((S_q + 3) / 4, 16)
    int q_base = blockIdx.x * kFaBQ;
    int qh = blockIdx.y;
    int kvh = qh >> 1;
    int tid = threadIdx.x;     // 0..127
    int warp = tid >> 5;       // 0..3 -> handles query row q_base + warp!
    int lane = tid & 31;       // 0..31 -> handles 4 head_dim elements: lane*4 .. lane*4+3!
    int qi = q_base + warp;
    bool q_valid = (qi < S_q);

    const float scale = 0.08838834764831845f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_valid) {
        const hip_bfloat16* qp = Q + ((size_t)qi * kQHeads + qh) * kHeadDim + lane * 4;
        q0 = static_cast<float>(qp[0]) * scale;
        q1 = static_cast<float>(qp[1]) * scale;
        q2 = static_cast<float>(qp[2]) * scale;
        q3 = static_cast<float>(qp[3]) * scale;
    }

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ hip_bfloat16 sK[kFaBK][kHeadDim];
    __shared__ hip_bfloat16 sV[kFaBK][kHeadDim];

    int total_k = is_causal ? min(S_ar + S_cur, q_base + kFaBQ) : (S_ar + S_cur);
    for (int k_base = 0; k_base < total_k; k_base += kFaBK) {
        int bk = min(kFaBK, total_k - k_base);
        // Cooperatively load bk x 128 elements (2048 bf16 = 512 uint2) with 128 threads
        for (int idx = tid; idx < bk * (kHeadDim / 4); idx += 128) {
            int j = idx >> 5;       // 0..bk-1 (since kHeadDim/4 = 32)
            int c4 = (idx & 31) * 4;
            int ki = k_base + j;
            const hip_bfloat16* kp = (ki < S_ar)
                ? (K_ar + ((size_t)ki * kKVHeads + kvh) * kHeadDim + c4)
                : (K_cur + ((size_t)(ki - S_ar) * kKVHeads + kvh) * kHeadDim + c4);
            const hip_bfloat16* vp = (ki < S_ar)
                ? (V_ar + ((size_t)ki * kKVHeads + kvh) * kHeadDim + c4)
                : (V_cur + ((size_t)(ki - S_ar) * kKVHeads + kvh) * kHeadDim + c4);
            *reinterpret_cast<uint64_t*>(&sK[j][c4]) = *reinterpret_cast<const uint64_t*>(kp);
            *reinterpret_cast<uint64_t*>(&sV[j][c4]) = *reinterpret_cast<const uint64_t*>(vp);
        }
        __syncthreads();

        if (q_valid) {
            int k_lim = is_causal ? min(bk, qi - k_base + 1) : bk;
            for (int j = 0; j < k_lim; ++j) {
                const hip_bfloat16* ks = &sK[j][lane * 4];
                const hip_bfloat16* vs = &sV[j][lane * 4];
                float dot = q0 * static_cast<float>(ks[0])
                          + q1 * static_cast<float>(ks[1])
                          + q2 * static_cast<float>(ks[2])
                          + q3 * static_cast<float>(ks[3]);
                // Pure wave32 shuffle reduction — ZERO __syncthreads() inside the KV loop!
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
                if (k_base + j == 0) {
                    m = dot;
                    l = 1.0f;
                    a0 = static_cast<float>(vs[0]);
                    a1 = static_cast<float>(vs[1]);
                    a2 = static_cast<float>(vs[2]);
                    a3 = static_cast<float>(vs[3]);
                } else {
                    float m_new = fmaxf(m, dot);
                    float alpha = expf(m - m_new);
                    float p = expf(dot - m_new);
                    l = l * alpha + p;
                    a0 = a0 * alpha + p * static_cast<float>(vs[0]);
                    a1 = a1 * alpha + p * static_cast<float>(vs[1]);
                    a2 = a2 * alpha + p * static_cast<float>(vs[2]);
                    a3 = a3 * alpha + p * static_cast<float>(vs[3]);
                    m = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = 1.0f / (l + 1e-9f);
        hip_bfloat16* op = O + ((size_t)qi * kQHeads + qh) * kHeadDim + lane * 4;
        op[0] = hip_bfloat16(a0 * inv_l);
        op[1] = hip_bfloat16(a1 * inv_l);
        op[2] = hip_bfloat16(a2 * inv_l);
        op[3] = hip_bfloat16(a3 * inv_l);
    }
}

// ── BF16 WMMA / hipBLASLt Batched GEMM Attention Helpers for NAR ──────────
// Pack Q [S_q, 16, 128] -> Q_bh [16, S_q, 128]
__global__ void y2_pack_q_bh_kernel(
    const hip_bfloat16* __restrict__ q_shd,
    hip_bfloat16* __restrict__ q_hsd,
    int S_q) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)S_q * kQHeads * kHeadDim;
    if (idx >= total) return;
    int d = (int)(idx % kHeadDim);
    size_t t = idx / kHeadDim;
    int h = (int)(t % kQHeads);
    int s = (int)(t / kQHeads);
    q_hsd[((size_t)h * S_q + s) * kHeadDim + d] = q_shd[idx];
}

// Pack [K_ar(S_ar) | K_nar(S_nar)] (each [*, 8, 128]) -> K_bh [8, S_k, 128] (and V likewise)
__global__ void y2_pack_kv_bh_kernel(
    const hip_bfloat16* __restrict__ k_ar,
    const hip_bfloat16* __restrict__ v_ar,
    const hip_bfloat16* __restrict__ k_nar,
    const hip_bfloat16* __restrict__ v_nar,
    hip_bfloat16* __restrict__ k_hsd,
    hip_bfloat16* __restrict__ v_hsd,
    int S_ar, int S_nar) {
    int S_k = S_ar + S_nar;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)S_k * kKVHeads * kHeadDim;
    if (idx >= total) return;
    int d = (int)(idx % kHeadDim);
    size_t t = idx / kHeadDim;
    int h = (int)(t % kKVHeads);
    int s = (int)(t / kKVHeads);
    const hip_bfloat16* kp = (s < S_ar)
        ? (k_ar + ((size_t)s * kKVHeads + h) * kHeadDim + d)
        : (k_nar + ((size_t)(s - S_ar) * kKVHeads + h) * kHeadDim + d);
    const hip_bfloat16* vp = (s < S_ar)
        ? (v_ar + ((size_t)s * kKVHeads + h) * kHeadDim + d)
        : (v_nar + ((size_t)(s - S_ar) * kKVHeads + h) * kHeadDim + d);
    size_t out_i = ((size_t)h * S_k + s) * kHeadDim + d;
    k_hsd[out_i] = *kp;
    v_hsd[out_i] = *vp;
}

// Softmax in-place over rows of S_f32 [B*M, S_k] -> P_bf16 [B*M, S_k]
// Grid: (B * M), Block: 256 threads
__global__ __launch_bounds__(256) void y2_softmax_f32_to_bf16_kernel(
    const float* __restrict__ scores,
    hip_bfloat16* __restrict__ probs,
    int rows, int cols, float scale) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* sr = scores + (size_t)r * cols;
    hip_bfloat16* pr = probs + (size_t)r * cols;

    float local_max = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, sr[c] * scale);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    float row_max = smem[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_sum += expf(sr[c] * scale - row_max);
    }
    smem[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / (smem[0] + 1e-9f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        pr[c] = hip_bfloat16(expf(sr[c] * scale - row_max) * inv_sum);
    }
}

// Unpack O_bh [16, S_q, 128] -> O_shd [S_q, 16, 128]
__global__ void y2_unpack_o_bh_kernel(
    const hip_bfloat16* __restrict__ o_hsd,
    hip_bfloat16* __restrict__ o_shd,
    int S_q) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)S_q * kQHeads * kHeadDim;
    if (idx >= total) return;
    int d = (int)(idx % kHeadDim);
    size_t t = idx / kHeadDim;
    int h = (int)(t % kQHeads);
    int s = (int)(t / kQHeads);
    o_shd[idx] = o_hsd[((size_t)h * S_q + s) * kHeadDim + d];
}

__global__ void y2_swiglu_kernel(
    const hip_bfloat16* __restrict__ gate_up, // [T, 2*FFN]
    hip_bfloat16* __restrict__ out,           // [T, FFN]
    int T, int ffn) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * ffn;
    if (idx >= total) return;
    int t = (int)(idx / ffn);
    int j = (int)(idx % ffn);
    float g = static_cast<float>(gate_up[(size_t)t * (2 * ffn) + j]);
    float u = static_cast<float>(gate_up[(size_t)t * (2 * ffn) + ffn + j]);
        // Note: __expf(-g) overflows to +inf for g < -88 -> 1/(1+inf) = 0; use expf for exactness
        float silu = g / (1.0f + expf(-g));
        out[idx] = hip_bfloat16(silu * u);
}

__global__ void y2_add_inplace_kernel(hip_bfloat16* __restrict__ a, const hip_bfloat16* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = hip_bfloat16(static_cast<float>(a[i]) + static_cast<float>(b[i]));
}

__global__ void y2_bf16_to_f32_kernel(const hip_bfloat16* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<float>(in[i]);
}

__global__ void y2_pad_f32_to_bf16_kernel(
    const float* __restrict__ state, hip_bfloat16* __restrict__ x_nar, int T_lat) {
    int N_nar = T_lat + 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N_nar * kLatentDim;
    if (idx >= total) return;
    int r = (int)(idx / kLatentDim);
    int c = (int)(idx % kLatentDim);
    float v = (r >= 1 && r <= T_lat) ? state[(size_t)(r - 1) * kLatentDim + c] : 0.0f;
    x_nar[idx] = hip_bfloat16(v);
}

__global__ void y2_add_bias_time_pos_kernel(
    hip_bfloat16* __restrict__ x,           // [N_nar, 2048]
    const hip_bfloat16* __restrict__ bias,  // [2048]
    const hip_bfloat16* __restrict__ t_emb, // [2048]
    const hip_bfloat16* __restrict__ pe,    // [max_frames, 2048]
    int N_nar) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N_nar * kHidden;
    if (idx >= total) return;
    int r = (int)(idx / kHidden);
    int c = (int)(idx % kHidden);
    float v = static_cast<float>(x[idx]) + static_cast<float>(bias[c])
            + static_cast<float>(t_emb[c]) + static_cast<float>(pe[(size_t)r * kHidden + c]);
    x[idx] = hip_bfloat16(v);
}

__global__ void y2_slice_add_bias_f32_kernel(
    const hip_bfloat16* __restrict__ in_bf16, // [N_nar, 64]
    const hip_bfloat16* __restrict__ bias,    // [64]
    float* __restrict__ out_f32,              // [T_lat, 64]
    int T_lat) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T_lat * kLatentDim;
    if (idx >= total) return;
    int r = (int)(idx / kLatentDim);
    int c = (int)(idx % kLatentDim);
    float v = static_cast<float>(in_bf16[(size_t)(r + 1) * kLatentDim + c]) + static_cast<float>(bias[c]);
    out_f32[idx] = v;
}

__global__ void y2_axpy_f32_kernel(
    const float* __restrict__ base, const float* __restrict__ vel, float* __restrict__ dst, float alpha, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = base[i] + alpha * vel[i];
}

__global__ void y2_time_embed_sin_kernel(float t_shifted, hip_bfloat16* __restrict__ out) {
    int j = threadIdx.x; // 0..127
    float freq = expf(-logf(10000.0f) * (float)j / 128.0f);
    float arg = t_shifted * freq;
    out[j] = hip_bfloat16(cosf(arg));
    out[j + 128] = hip_bfloat16(sinf(arg));
}

// Single-row BF16 linear y[N] = x[K] * W[N, K]^T + bias[N] (avoids hipBLASLt M=1 edge cases)
__global__ void y2_bf16_matvec_bias_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ W,
    const hip_bfloat16* __restrict__ bias,
    hip_bfloat16* __restrict__ y,
    int N, int K, int apply_silu) {
    int r = blockIdx.x;
    if (r >= N) return;
    const hip_bfloat16* wr = W + (size_t)r * K;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        acc += static_cast<float>(x[i]) * static_cast<float>(wr[i]);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float v = smem[0] + (bias ? static_cast<float>(bias[r]) : 0.0f);
        if (apply_silu) v = v / (1.0f + expf(-v));
        y[r] = hip_bfloat16(v);
    }
}

// ── Weight structs ────────────────────────────────────────────────────────

struct QLinear {
    bool is_u4 = false;
    int rows = 0, cols = 0;
    int8_t* w8 = nullptr;
    float* s8 = nullptr;
    uint8_t* u4_qw = nullptr;
    __half* u4_sc = nullptr;
    __half* u4_mn = nullptr;
};

struct ArLayerW {
    hip_bfloat16* in_norm = nullptr;
    QLinear qkv;
    hip_bfloat16* q_norm = nullptr;
    hip_bfloat16* k_norm = nullptr;
    QLinear o_proj;
    hip_bfloat16* post_norm = nullptr;
    QLinear gate_up;
    QLinear down_proj;
};

struct NarLayerW {
    hip_bfloat16* in_norm = nullptr;
    hip_bfloat16* qkv = nullptr;
    hip_bfloat16* q_norm = nullptr;
    hip_bfloat16* k_norm = nullptr;
    hip_bfloat16* o_proj = nullptr;
    hip_bfloat16* pre_mlp_norm = nullptr;
    hip_bfloat16* gate_up = nullptr;
    hip_bfloat16* down_proj = nullptr;
};

static int load_raw_gpu(const HaloStFile& st, const std::string& name, void** dst, size_t* out_bytes = nullptr) {
    const HaloStTensorMeta* m = st.tensor(name);
    if (!m) {
        std::fprintf(stderr, "[yue2] missing tensor: %s\n", name.c_str());
        return -1;
    }
    const size_t nbytes = static_cast<size_t>(m->off1 - m->off0);
    Y2_HIP_CHECK(hipMalloc(dst, nbytes));
    Y2_HIP_CHECK(hipMemcpy(*dst, st.data_base + m->off0, nbytes, hipMemcpyHostToDevice));
    if (out_bytes) *out_bytes = nbytes;
    return 0;
}

static int load_qlinear(const HaloStFile& st, const std::string& base, QLinear& q, int rows, int cols) {
    q.rows = rows;
    q.cols = cols;
    if (st.meta.find(base + ".scales") != st.meta.end()) {
        q.is_u4 = true;
        if (load_raw_gpu(st, base + ".qweight", (void**)&q.u4_qw) != 0) return -1;
        if (load_raw_gpu(st, base + ".scales", (void**)&q.u4_sc) != 0) return -1;
        if (load_raw_gpu(st, base + ".mins", (void**)&q.u4_mn) != 0) return -1;
    } else {
        q.is_u4 = false;
        if (load_raw_gpu(st, base + ".weight", (void**)&q.w8) != 0) return -1;
        if (load_raw_gpu(st, base + ".scale", (void**)&q.s8) != 0) return -1;
    }
    return 0;
}

static void free_qlinear(QLinear& q) {
    if (q.w8) (void)hipFree(q.w8);
    if (q.s8) (void)hipFree(q.s8);
    if (q.u4_qw) (void)hipFree(q.u4_qw);
    if (q.u4_sc) (void)hipFree(q.u4_sc);
    if (q.u4_mn) (void)hipFree(q.u4_mn);
    q = {};
}

} // namespace

struct HaloYue2Engine {
    hipStream_t stream = nullptr;
    hipblasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;
    int max_ctx = 8192;
    int vocab_start = 0;
    int vocab_count = kVocab;
    std::string last_err;

    // AR weights
    HaloStFile st_ar;
    const hip_bfloat16* embed_mmap = nullptr; // [kVocab, kHidden] BF16 demand-paged via mmap
    ArLayerW ar_layers[kLayers];
    hip_bfloat16* final_norm = nullptr;
    QLinear lm_head;

    // NAR weights
    NarLayerW nar_layers[kLayers];
    hip_bfloat16* vae2llm_w = nullptr;
    hip_bfloat16* vae2llm_b = nullptr;
    hip_bfloat16* llm2vae_w = nullptr;
    hip_bfloat16* llm2vae_b = nullptr;
    hip_bfloat16* time_w0 = nullptr;
    hip_bfloat16* time_b0 = nullptr;
    hip_bfloat16* time_w2 = nullptr;
    hip_bfloat16* time_b2 = nullptr;
    hip_bfloat16* latent_pe = nullptr;

    // KV cache: [kLayers, max_ctx, kKVDim]
    hip_bfloat16* k_cache = nullptr;
    hip_bfloat16* v_cache = nullptr;

    // Reusable scratch
    hip_bfloat16* d_dequant = nullptr; // max linear: [12288, 2048] = 50 MB
    hip_bfloat16* d_h = nullptr;
    hip_bfloat16* d_norm = nullptr;
    hip_bfloat16* d_qkv = nullptr;
    hip_bfloat16* d_q = nullptr;
    hip_bfloat16* d_k = nullptr;
    hip_bfloat16* d_v = nullptr;
    hip_bfloat16* d_attn = nullptr;
    hip_bfloat16* d_gate_up = nullptr;
    hip_bfloat16* d_mlp = nullptr;
    hip_bfloat16* d_logits_bf16 = nullptr;
    float* d_logits = nullptr;
    float* d_gqa_part_o = nullptr;
    float* d_gqa_part_m = nullptr;
    float* d_gqa_part_l = nullptr;
    int32_t* d_tok_id = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_ids_buf = nullptr;
    size_t cap_ids = 0;
    size_t cap_seq = 0;

    // NAR ODE scratch
    hip_bfloat16* d_t_sin = nullptr;
    hip_bfloat16* d_t_h = nullptr;
    hip_bfloat16* d_t_emb = nullptr;
    hip_bfloat16* d_x_nar = nullptr;
    hip_bfloat16* d_vel_bf16 = nullptr;
    float* d_state = nullptr;
    float* d_mid = nullptr;
    float* d_vel = nullptr;
    size_t cap_nar = 0;

    // WMMA hipBLASLt NAR Attention scratch (chunked Q_chunk=256 -> tiny memory, 100% WMMA!)
    static constexpr int kNarAttnQChunk = 256;
    hip_bfloat16* d_q_bh = nullptr;     // [16, N_nar, 128]
    hip_bfloat16* d_k_bh = nullptr;     // [8, S_k, 128]
    hip_bfloat16* d_v_bh = nullptr;     // [8, S_k, 128]
    hip_bfloat16* d_o_bh = nullptr;     // [16, N_nar, 128]
    float* d_attn_scores = nullptr;     // [16, kNarAttnQChunk, S_k] F32
    hip_bfloat16* d_attn_probs = nullptr; // [16, kNarAttnQChunk, S_k] BF16
    size_t cap_attn_sk = 0;
    size_t cap_attn_sq = 0;

    // HIP Graph for single-token AR decode
    hipGraph_t dec_graph = nullptr;
    hipGraphExec_t dec_exec = nullptr;
    int graph_vocab_start = -1;
    int graph_vocab_count = -1;

    int ensure_seq(size_t T) {
        if (T <= cap_seq) return 0;
        auto realloc_bf16 = [](hip_bfloat16** p, size_t n) -> int {
            if (*p) (void)hipFree(*p);
            Y2_HIP_CHECK(hipMalloc(p, n * sizeof(hip_bfloat16)));
            return 0;
        };
        if (realloc_bf16(&d_h, T * kHidden) != 0) return -1;
        if (realloc_bf16(&d_norm, T * kHidden) != 0) return -1;
        if (realloc_bf16(&d_qkv, T * kQKVDim) != 0) return -1;
        if (realloc_bf16(&d_q, T * kQDim) != 0) return -1;
        if (realloc_bf16(&d_k, T * kKVDim) != 0) return -1;
        if (realloc_bf16(&d_v, T * kKVDim) != 0) return -1;
        if (realloc_bf16(&d_attn, T * kQDim) != 0) return -1;
        if (realloc_bf16(&d_gate_up, T * kGateUpDim) != 0) return -1;
        if (realloc_bf16(&d_mlp, T * kFfn) != 0) return -1;
        cap_seq = T;
        return 0;
    }

    int ensure_nar(size_t T_lat) {
        if (T_lat <= cap_nar) return 0;
        size_t N_nar = T_lat + 2;
        if (d_x_nar) (void)hipFree(d_x_nar);
        if (d_vel_bf16) (void)hipFree(d_vel_bf16);
        if (d_state) (void)hipFree(d_state);
        if (d_mid) (void)hipFree(d_mid);
        if (d_vel) (void)hipFree(d_vel);
        Y2_HIP_CHECK(hipMalloc(&d_x_nar, N_nar * kLatentDim * sizeof(hip_bfloat16)));
        Y2_HIP_CHECK(hipMalloc(&d_vel_bf16, N_nar * kLatentDim * sizeof(hip_bfloat16)));
        Y2_HIP_CHECK(hipMalloc(&d_state, T_lat * kLatentDim * sizeof(float)));
        Y2_HIP_CHECK(hipMalloc(&d_mid, T_lat * kLatentDim * sizeof(float)));
        Y2_HIP_CHECK(hipMalloc(&d_vel, T_lat * kLatentDim * sizeof(float)));
        cap_nar = T_lat;
        return 0;
    }

    int ensure_nar_attn(size_t S_q, size_t S_k) {
        if (S_q > cap_attn_sq) {
            if (d_q_bh) (void)hipFree(d_q_bh);
            if (d_o_bh) (void)hipFree(d_o_bh);
            Y2_HIP_CHECK(hipMalloc(&d_q_bh, (size_t)kQHeads * S_q * kHeadDim * sizeof(hip_bfloat16)));
            Y2_HIP_CHECK(hipMalloc(&d_o_bh, (size_t)kQHeads * S_q * kHeadDim * sizeof(hip_bfloat16)));
            cap_attn_sq = S_q;
        }
        if (S_k > cap_attn_sk) {
            if (d_k_bh) (void)hipFree(d_k_bh);
            if (d_v_bh) (void)hipFree(d_v_bh);
            if (d_attn_scores) (void)hipFree(d_attn_scores);
            if (d_attn_probs) (void)hipFree(d_attn_probs);
            Y2_HIP_CHECK(hipMalloc(&d_k_bh, (size_t)kKVHeads * S_k * kHeadDim * sizeof(hip_bfloat16)));
            Y2_HIP_CHECK(hipMalloc(&d_v_bh, (size_t)kKVHeads * S_k * kHeadDim * sizeof(hip_bfloat16)));
            Y2_HIP_CHECK(hipMalloc(&d_attn_scores, (size_t)kQHeads * kNarAttnQChunk * S_k * sizeof(float)));
            Y2_HIP_CHECK(hipMalloc(&d_attn_probs, (size_t)kQHeads * kNarAttnQChunk * S_k * sizeof(hip_bfloat16)));
            cap_attn_sk = S_k;
        }
        return 0;
    }

    // Batched BF16 WMMA GEMM for NAR GQA Attention (8 KV heads, 2 Q heads per KV head):
    // Step 1: Scores[kvh, 2*qc, S_k] (F32) = Q[kvh, 2*qc, 128] * K[kvh, S_k, 128]^T
    //   (Since Q_bh is [16, S_q, 128] and 2 adjacent Q heads share 1 KV head, for a chunk of qc rows
    //    we run 2 strided-batched calls of batch=8 (even Q heads 2*kvh and odd Q heads 2*kvh+1)!)
    int nar_wmma_attention(const hip_bfloat16* Q_shd,
                           const hip_bfloat16* K_ar, const hip_bfloat16* V_ar,
                           const hip_bfloat16* K_nar, const hip_bfloat16* V_nar,
                           hip_bfloat16* O_shd, int N_nar, int S_ar) {
        const int S_k = S_ar + N_nar;
        if (ensure_nar_attn((size_t)N_nar, (size_t)S_k) != 0) return -1;
        const int blk = 256;
        size_t nq = (size_t)N_nar * kQHeads * kHeadDim;
        hipLaunchKernelGGL(y2_pack_q_bh_kernel, dim3((int)((nq + blk - 1) / blk)), dim3(blk), 0, stream,
                           Q_shd, d_q_bh, N_nar);
        size_t nkv = (size_t)S_k * kKVHeads * kHeadDim;
        hipLaunchKernelGGL(y2_pack_kv_bh_kernel, dim3((int)((nkv + blk - 1) / blk)), dim3(blk), 0, stream,
                           K_ar, V_ar, K_nar, V_nar, d_k_bh, d_v_bh, S_ar, N_nar);

        const float scale = 0.08838834764831845f;
        const float one = 1.0f, zero = 0.0f;
        const int batch = kKVHeads; // 8 KV heads
        const int64_t kv_stride = (int64_t)S_k * kHeadDim;
        const int64_t q_stride2 = (int64_t)2 * N_nar * kHeadDim; // stride between Q[2*h] and Q[2*(h+1)]

        for (int q0 = 0; q0 < N_nar; q0 += kNarAttnQChunk) {
            int qc = std::min(kNarAttnQChunk, N_nar - q0);
            const int64_t s_stride = (int64_t)qc * S_k;

            // 1. Batched S[8, qc, S_k] = Q_chunk[8, qc, 128] * K[8, S_k, 128]^T
            // In col-major: S_cm[S_k, qc] = K_cm[128, S_k]^T * Q_cm[128, qc]
            hipblasLtMatmulDesc_t op_qk = nullptr, op_pv = nullptr;
            hipblasLtMatrixLayout_t lK = nullptr, lQ = nullptr, lS = nullptr;
            hipblasLtMatrixLayout_t lV = nullptr, lP = nullptr, lO = nullptr;
            hipblasLtMatmulPreference_t pref = nullptr;
            hipblasOperation_t transT = HIPBLAS_OP_T, transN = HIPBLAS_OP_N;

            Y2_LT_CHECK(hipblasLtMatmulDescCreate(&op_qk, HIPBLAS_COMPUTE_32F, HIP_R_32F));
            Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(op_qk, HIPBLASLT_MATMUL_DESC_TRANSA, &transT, sizeof(transT)));
            Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(op_qk, HIPBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN)));

            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&lK, HIP_R_16BF, kHeadDim, S_k, kHeadDim));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lK, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lK, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &kv_stride, sizeof(kv_stride)));

            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&lQ, HIP_R_16BF, kHeadDim, qc, kHeadDim));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lQ, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lQ, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &q_stride2, sizeof(q_stride2)));

            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&lS, HIP_R_32F, S_k, qc, S_k));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lS, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lS, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s_stride, sizeof(s_stride)));

            Y2_LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
            Y2_LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));

            hipblasLtMatmulHeuristicResult_t h_qk{};
            int ret_qk = 0;
            Y2_LT_CHECK(hipblasLtMatmulAlgoGetHeuristic(lt, op_qk, lK, lQ, lS, lS, pref, 1, &h_qk, &ret_qk));
            if (ret_qk == 0) {
                std::fprintf(stderr, "[yue2] no QK WMMA heuristic for qc=%d S_k=%d\n", qc, S_k);
                return -1;
            }

            // 2. Batched O[8, qc, 128] = P[8, qc, S_k] * V[8, S_k, 128]
            // In col-major: O_cm[128, qc] = V_cm[128, S_k] * P_cm[S_k, qc]
            Y2_LT_CHECK(hipblasLtMatmulDescCreate(&op_pv, HIPBLAS_COMPUTE_32F, HIP_R_32F));
            Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(op_pv, HIPBLASLT_MATMUL_DESC_TRANSA, &transN, sizeof(transN)));
            Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(op_pv, HIPBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN)));

            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&lV, HIP_R_16BF, kHeadDim, S_k, kHeadDim));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lV, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lV, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &kv_stride, sizeof(kv_stride)));

            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&lP, HIP_R_16BF, S_k, qc, S_k));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lP, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lP, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &s_stride, sizeof(s_stride)));

            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&lO, HIP_R_16BF, kHeadDim, qc, kHeadDim));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lO, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            Y2_LT_CHECK(hipblasLtMatrixLayoutSetAttribute(lO, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &q_stride2, sizeof(q_stride2)));

            hipblasLtMatmulHeuristicResult_t h_pv{};
            int ret_pv = 0;
            Y2_LT_CHECK(hipblasLtMatmulAlgoGetHeuristic(lt, op_pv, lV, lP, lO, lO, pref, 1, &h_pv, &ret_pv));
            if (ret_pv == 0) {
                std::fprintf(stderr, "[yue2] no PV WMMA heuristic for qc=%d S_k=%d\n", qc, S_k);
                return -1;
            }

            // Execute both GQA sub-groups (g=0: even Q heads, g=1: odd Q heads)
            for (int g = 0; g < 2; ++g) {
                const hip_bfloat16* q_ptr = d_q_bh + ((size_t)g * N_nar + q0) * kHeadDim;
                hip_bfloat16* o_ptr = d_o_bh + ((size_t)g * N_nar + q0) * kHeadDim;
                Y2_LT_CHECK(hipblasLtMatmul(lt, op_qk, &one, d_k_bh, lK, q_ptr, lQ, &zero,
                                            d_attn_scores, lS, d_attn_scores, lS,
                                            &h_qk.algo, lt_ws, lt_ws_bytes, stream));
                hipLaunchKernelGGL(y2_softmax_f32_to_bf16_kernel, dim3(batch * qc), dim3(256), 0, stream,
                                   d_attn_scores, d_attn_probs, batch * qc, S_k, scale);
                Y2_LT_CHECK(hipblasLtMatmul(lt, op_pv, &one, d_v_bh, lV, d_attn_probs, lP, &zero,
                                            o_ptr, lO, o_ptr, lO,
                                            &h_pv.algo, lt_ws, lt_ws_bytes, stream));
            }

            (void)hipblasLtMatmulPreferenceDestroy(pref);
            (void)hipblasLtMatrixLayoutDestroy(lO);
            (void)hipblasLtMatrixLayoutDestroy(lP);
            (void)hipblasLtMatrixLayoutDestroy(lV);
            (void)hipblasLtMatrixLayoutDestroy(lS);
            (void)hipblasLtMatrixLayoutDestroy(lQ);
            (void)hipblasLtMatrixLayoutDestroy(lK);
            (void)hipblasLtMatmulDescDestroy(op_pv);
            (void)hipblasLtMatmulDescDestroy(op_qk);
        }

        hipLaunchKernelGGL(y2_unpack_o_bh_kernel, dim3((int)((nq + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_o_bh, O_shd, N_nar);
        return 0;
    }

    // Row-major Y[M, N] = X[M, K] * W^T where W is [N, K] row-major (BF16)
    // Col-major: Y_cm[N, M] = W_cm[K, N]^T * X_cm[K, M]
    int gemm_bf16_nt(const hip_bfloat16* X, const hip_bfloat16* W, hip_bfloat16* Y, int M, int N, int K) {
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t layW = nullptr, layX = nullptr, layY = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        hipblasOperation_t transT = HIPBLAS_OP_T, transN = HIPBLAS_OP_N;
        Y2_LT_CHECK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &transT, sizeof(transT)));
        Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN)));
        Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&layW, HIP_R_16BF, K, N, K));
        Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&layX, HIP_R_16BF, K, M, K));
        Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&layY, HIP_R_16BF, N, M, N));
        Y2_LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
        Y2_LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));

        hipblasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        Y2_LT_CHECK(hipblasLtMatmulAlgoGetHeuristic(lt, op, layW, layX, layY, layY, pref, 1, &heur, &returned));
        if (returned == 0) {
            std::fprintf(stderr, "[yue2] no hipBLASLt heuristic for M=%d N=%d K=%d\n", M, N, K);
            return -1;
        }
        float alpha = 1.0f, beta = 0.0f;
        Y2_LT_CHECK(hipblasLtMatmul(lt, op, &alpha, W, layW, X, layX, &beta, Y, layY, Y, layY, &heur.algo, lt_ws, lt_ws_bytes, stream));

        (void)hipblasLtMatmulPreferenceDestroy(pref);
        (void)hipblasLtMatrixLayoutDestroy(layY);
        (void)hipblasLtMatrixLayoutDestroy(layX);
        (void)hipblasLtMatrixLayoutDestroy(layW);
        (void)hipblasLtMatmulDescDestroy(op);
        return 0;
    }

    int run_qlinear_gemv(const QLinear& q, const hip_bfloat16* x, hip_bfloat16* y, int row_start = 0, int row_count = -1) {
        int r = (row_count > 0) ? row_count : q.rows;
        if (q.is_u4) {
            const uint8_t* qw = q.u4_qw + (size_t)row_start * (q.cols / 2);
            const __half* sc = q.u4_sc + (size_t)row_start * (q.cols / 32);
            const __half* mn = q.u4_mn + (size_t)row_start * (q.cols / 32);
            launch_u4a16_g32_gemv(qw, sc, mn, x, y, r, q.cols, stream);
        } else {
            const int8_t* w = q.w8 + (size_t)row_start * q.cols;
            const float* s = q.s8 + row_start;
            launch_w8a16_gemv(w, s, x, y, r, q.cols, stream);
        }
        return 0;
    }

    int run_qlinear_gemm(const QLinear& q, const hip_bfloat16* X, hip_bfloat16* Y, int M) {
        if (M == 1) return run_qlinear_gemv(q, X, Y);
        if (q.is_u4) {
            size_t total = (size_t)q.rows * q.cols;
            int blk = 256;
            hipLaunchKernelGGL(y2_u4a16_dequant_kernel, dim3((int)((total + blk - 1) / blk)), dim3(blk), 0, stream,
                               q.u4_qw, q.u4_sc, q.u4_mn, d_dequant, q.rows, q.cols);
        } else {
            launch_w8a16_dequant(q.w8, q.s8, d_dequant, (size_t)q.rows * (size_t)q.cols, q.cols, stream);
        }
        return gemm_bf16_nt(X, d_dequant, Y, M, q.rows, q.cols);
    }

    int ar_prefill_internal(const int32_t* token_ids, int length, bool compute_logits) {
        if (length <= 0 || length > max_ctx) return -1;
        if (ensure_seq((size_t)length) != 0) return -1;
        int blk = 256;
        size_t nh = (size_t)length * kHidden;
        std::vector<hip_bfloat16> h_emb(nh);
        for (int s = 0; s < length; ++s) {
            int tid = token_ids[s];
            if (tid < 0 || tid >= kVocab) tid = 0;
            std::memcpy(h_emb.data() + (size_t)s * kHidden,
                        embed_mmap + (size_t)tid * kHidden,
                        (size_t)kHidden * sizeof(hip_bfloat16));
        }
        Y2_HIP_CHECK(hipMemcpyAsync(d_h, h_emb.data(), nh * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream));

        const size_t kv_layer_stride = (size_t)max_ctx * kKVDim;
        for (int l = 0; l < kLayers; ++l) {
            const auto& L = ar_layers[l];
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(length), dim3(256), 0, stream,
                               d_h, L.in_norm, d_norm, length, kHidden, kRmsEps);
            if (run_qlinear_gemm(L.qkv, d_norm, d_qkv, length) != 0) return -1;
            hip_bfloat16* kc = k_cache + (size_t)l * kv_layer_stride;
            hip_bfloat16* vc = v_cache + (size_t)l * kv_layer_stride;
            hipLaunchKernelGGL(y2_qkv_qknorm_rope_kernel, dim3(32, length), dim3(128), 0, stream,
                               d_qkv, L.q_norm, L.k_norm, d_q, kc, vc, length, 0, nullptr);
            hipLaunchKernelGGL(y2_flash_attn_kernel, dim3((length + kFaBQ - 1) / kFaBQ, kQHeads), dim3(128), 0, stream,
                               d_q, nullptr, nullptr, kc, vc, d_attn, length, 0, length, 1);
            if (run_qlinear_gemm(L.o_proj, d_attn, d_norm, length) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);

            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(length), dim3(256), 0, stream,
                               d_h, L.post_norm, d_norm, length, kHidden, kRmsEps);
            if (run_qlinear_gemm(L.gate_up, d_norm, d_gate_up, length) != 0) return -1;
            size_t nf = (size_t)length * kFfn;
            hipLaunchKernelGGL(y2_swiglu_kernel, dim3((int)((nf + blk - 1) / blk)), dim3(blk), 0, stream,
                               d_gate_up, d_mlp, length, kFfn);
            if (run_qlinear_gemm(L.down_proj, d_mlp, d_norm, length) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);
        }

        if (compute_logits) {
            const hip_bfloat16* last_h = d_h + (size_t)(length - 1) * kHidden;
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                               last_h, final_norm, d_norm, 1, kHidden, kRmsEps);
            if (run_qlinear_gemv(lm_head, d_norm, d_logits_bf16, vocab_start, vocab_count) != 0) return -1;
            hipLaunchKernelGGL(y2_bf16_to_f32_kernel, dim3((vocab_count + 255) / 256), dim3(256), 0, stream,
                               d_logits_bf16, d_logits, vocab_count);
        }
        Y2_HIP_CHECK(hipStreamSynchronize(stream));
        return 0;
    }

    void invalidate_graph() {
        if (dec_exec) { (void)hipGraphExecDestroy(dec_exec); dec_exec = nullptr; }
        if (dec_graph) { (void)hipGraphDestroy(dec_graph); dec_graph = nullptr; }
        graph_vocab_start = -1;
        graph_vocab_count = -1;
    }

    int capture_decode_graph() {
        invalidate_graph();
        if (ensure_seq(1) != 0) return -1;
        Y2_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        int blk = 256;
        // d_h is uploaded directly from demand-paged embed_mmap before hipGraphLaunch
        const size_t kv_layer_stride = (size_t)max_ctx * kKVDim;
        for (int l = 0; l < kLayers; ++l) {
            const auto& L = ar_layers[l];
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                               d_h, L.in_norm, d_norm, 1, kHidden, kRmsEps);
            (void)run_qlinear_gemv(L.qkv, d_norm, d_qkv);
            hipLaunchKernelGGL(y2_qkv_qknorm_rope_kernel, dim3(32, 1), dim3(128), 0, stream,
                               d_qkv, L.q_norm, L.k_norm, d_q, d_k, d_v, 1, 0, d_pos);
            hip_bfloat16* kc = k_cache + (size_t)l * kv_layer_stride;
            hip_bfloat16* vc = v_cache + (size_t)l * kv_layer_stride;
            hipLaunchKernelGGL(y2_kv_write_one_kernel, dim3(kKVDim / blk), dim3(blk), 0, stream,
                               d_k, d_v, kc, vc, d_pos);
            hipLaunchKernelGGL(y2_gqa_decode_splitk_s1, dim3(kQHeads, kGqaSplits), dim3(32), 0, stream,
                               d_q, kc, vc, d_gqa_part_o, d_gqa_part_m, d_gqa_part_l, d_pos);
            hipLaunchKernelGGL(y2_gqa_decode_splitk_s2, dim3(kQHeads), dim3(128), 0, stream,
                               d_gqa_part_o, d_gqa_part_m, d_gqa_part_l, d_attn);
            (void)run_qlinear_gemv(L.o_proj, d_attn, d_norm);
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3(kHidden / blk), dim3(blk), 0, stream, d_h, d_norm, kHidden);

            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                               d_h, L.post_norm, d_norm, 1, kHidden, kRmsEps);
            (void)run_qlinear_gemv(L.gate_up, d_norm, d_gate_up);
            hipLaunchKernelGGL(y2_swiglu_kernel, dim3(kFfn / blk), dim3(blk), 0, stream,
                               d_gate_up, d_mlp, 1, kFfn);
            (void)run_qlinear_gemv(L.down_proj, d_mlp, d_norm);
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3(kHidden / blk), dim3(blk), 0, stream, d_h, d_norm, kHidden);
        }
        hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                           d_h, final_norm, d_norm, 1, kHidden, kRmsEps);
        (void)run_qlinear_gemv(lm_head, d_norm, d_logits_bf16, vocab_start, vocab_count);
        hipLaunchKernelGGL(y2_bf16_to_f32_kernel, dim3((vocab_count + 255) / 256), dim3(256), 0, stream,
                           d_logits_bf16, d_logits, vocab_count);
        Y2_HIP_CHECK(hipStreamEndCapture(stream, &dec_graph));
        Y2_HIP_CHECK(hipGraphInstantiate(&dec_exec, dec_graph, nullptr, nullptr, 0));
        graph_vocab_start = vocab_start;
        graph_vocab_count = vocab_count;
        return 0;
    }

    int nar_velocity_eval(const float* d_st, float raw_t, int S_ar, int visible_ar, int T_lat, float* d_out_vel) {
        const int N_nar = T_lat + 2;
        const int blk = 256;
        // 1. t_shifted = sigmoid(raw_t) (timestep_shift == 1.0)
        float t_shifted = 1.0f / (1.0f + std::exp(-raw_t));
        // Compute time_emb [2048] on host? No, in kernel — and remove per-GEMM sync (keep stream async!)
        hipLaunchKernelGGL(y2_time_embed_sin_kernel, dim3(1), dim3(128), 0, stream, t_shifted, d_t_sin);
        hipLaunchKernelGGL(y2_bf16_matvec_bias_kernel, dim3(kHidden), dim3(256), 0, stream,
                           d_t_sin, time_w0, time_b0, d_t_h, kHidden, kTimeFreq, 1);
        hipLaunchKernelGGL(y2_bf16_matvec_bias_kernel, dim3(kHidden), dim3(256), 0, stream,
                           d_t_h, time_w2, time_b2, d_t_emb, kHidden, kHidden, 0);

        // 2. Pad state -> x_nar [N_nar, 64] -> vae2llm -> + bias + t_emb + latent_pe
        size_t n_pad = (size_t)N_nar * kLatentDim;
        hipLaunchKernelGGL(y2_pad_f32_to_bf16_kernel, dim3((int)((n_pad + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_st, d_x_nar, T_lat);
        if (gemm_bf16_nt(d_x_nar, vae2llm_w, d_h, N_nar, kHidden, kLatentDim) != 0) return -1;
        size_t nh = (size_t)N_nar * kHidden;
        hipLaunchKernelGGL(y2_add_bias_time_pos_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_h, vae2llm_b, d_t_emb, latent_pe, N_nar);

        // 3. 28 NAR MoT layers attending to frozen AR KV [0..visible_ar) + NAR KV [0..N_nar)
        const size_t kv_layer_stride = (size_t)max_ctx * kKVDim;
        for (int l = 0; l < kLayers; ++l) {
            const auto& L = nar_layers[l];
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(N_nar), dim3(256), 0, stream,
                               d_h, L.in_norm, d_norm, N_nar, kHidden, kRmsEps);
            if (gemm_bf16_nt(d_norm, L.qkv, d_qkv, N_nar, kQKVDim, kHidden) != 0) return -1;
            hipLaunchKernelGGL(y2_qkv_qknorm_rope_kernel, dim3(32, N_nar), dim3(128), 0, stream,
                               d_qkv, L.q_norm, L.k_norm, d_q, d_k, d_v, N_nar, S_ar, nullptr);
            const hip_bfloat16* kc = k_cache + (size_t)l * kv_layer_stride;
            const hip_bfloat16* vc = v_cache + (size_t)l * kv_layer_stride;
            if (nar_wmma_attention(d_q, kc, vc, d_k, d_v, d_attn, N_nar, visible_ar) != 0) return -1;
            if (gemm_bf16_nt(d_attn, L.o_proj, d_norm, N_nar, kHidden, kQDim) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);

            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(N_nar), dim3(256), 0, stream,
                               d_h, L.pre_mlp_norm, d_norm, N_nar, kHidden, kRmsEps);
            if (gemm_bf16_nt(d_norm, L.gate_up, d_gate_up, N_nar, kGateUpDim, kHidden) != 0) return -1;
            size_t nf = (size_t)N_nar * kFfn;
            hipLaunchKernelGGL(y2_swiglu_kernel, dim3((int)((nf + blk - 1) / blk)), dim3(blk), 0, stream,
                               d_gate_up, d_mlp, N_nar, kFfn);
            if (gemm_bf16_nt(d_mlp, L.down_proj, d_norm, N_nar, kHidden, kFfn) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);
        }

        // 4. Shared final_norm -> llm2vae + bias -> slice [1..1+T_lat)
        hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(N_nar), dim3(256), 0, stream,
                           d_h, final_norm, d_norm, N_nar, kHidden, kRmsEps);
        if (gemm_bf16_nt(d_norm, llm2vae_w, d_vel_bf16, N_nar, kLatentDim, kHidden) != 0) return -1;
        size_t n_lat = (size_t)T_lat * kLatentDim;
        hipLaunchKernelGGL(y2_slice_add_bias_f32_kernel, dim3((int)((n_lat + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_vel_bf16, llm2vae_b, d_out_vel, T_lat);
        return 0;
    }
};

static double clamped_logit(double t) {
    if (t <= 1e-12) return -20.0;
    if (t >= 1.0 - 1e-12) return 20.0;
    double v = std::log(t / (1.0 - t));
    return std::max(-20.0, std::min(20.0, v));
}

extern "C" {

HaloYue2Engine* halo_yue2_create(const char* ar_path, const char* nar_path, int max_ctx) {
    HaloStFile st_nar;
    auto* e = new HaloYue2Engine();
    if (!e->st_ar.open_file(ar_path) || !st_nar.open_file(nar_path)) {
        std::fprintf(stderr, "[yue2] failed opening %s or %s\n", ar_path, nar_path);
        halo_yue2_destroy(e);
        return nullptr;
    }
    HaloStFile& st_ar = e->st_ar;
    e->max_ctx = (max_ctx > 0) ? max_ctx : 8192;
    if (hipStreamCreate(&e->stream) != hipSuccess || hipblasLtCreate(&e->lt) != HIPBLAS_STATUS_SUCCESS) {
        halo_yue2_destroy(e);
        return nullptr;
    }
    if (hipMalloc(&e->lt_ws, e->lt_ws_bytes) != hipSuccess ||
        hipMalloc(&e->d_dequant, (size_t)kGateUpDim * kHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_logits_bf16, (size_t)kVocab * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_logits, (size_t)kVocab * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_gqa_part_o, (size_t)kQHeads * kGqaSplits * kHeadDim * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_gqa_part_m, (size_t)kQHeads * kGqaSplits * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_gqa_part_l, (size_t)kQHeads * kGqaSplits * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_tok_id, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&e->d_pos, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&e->d_t_sin, kTimeFreq * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_t_h, kHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_t_emb, kHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->k_cache, (size_t)kLayers * e->max_ctx * kKVDim * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->v_cache, (size_t)kLayers * e->max_ctx * kKVDim * sizeof(hip_bfloat16)) != hipSuccess) {
        halo_yue2_destroy(e);
        return nullptr;
    }

    // Load AR weights (demand-page embed_tokens via mmap — saves ~608 MiB GPU GTT!)
    const auto* emb_meta = st_ar.find("model.embed_tokens.weight");
    const size_t emb_bytes = (size_t)kVocab * kHidden * sizeof(hip_bfloat16);
    if (!emb_meta || emb_meta->off1 - emb_meta->off0 != emb_bytes) {
        std::fprintf(stderr, "[yue2] missing or wrong-size model.embed_tokens.weight\n");
        halo_yue2_destroy(e);
        return nullptr;
    }
    e->embed_mmap = reinterpret_cast<const hip_bfloat16*>(st_ar.data_base + emb_meta->off0);
    madvise(st_ar.mapped, st_ar.file_sz, MADV_RANDOM);
    if (load_raw_gpu(st_ar, "model.norm.weight", (void**)&e->final_norm) != 0 ||
        load_qlinear(st_ar, "lm_head", e->lm_head, kVocab, kHidden) != 0) {
        halo_yue2_destroy(e);
        return nullptr;
    }
    for (int l = 0; l < kLayers; ++l) {
        std::string p = "model.layers." + std::to_string(l);
        auto& L = e->ar_layers[l];
        if (load_raw_gpu(st_ar, p + ".input_layernorm.weight", (void**)&L.in_norm) != 0 ||
            load_qlinear(st_ar, p + ".self_attn.qkv_proj", L.qkv, kQKVDim, kHidden) != 0 ||
            load_raw_gpu(st_ar, p + ".self_attn.q_norm.weight", (void**)&L.q_norm) != 0 ||
            load_raw_gpu(st_ar, p + ".self_attn.k_norm.weight", (void**)&L.k_norm) != 0 ||
            load_qlinear(st_ar, p + ".self_attn.o_proj", L.o_proj, kHidden, kQDim) != 0 ||
            load_raw_gpu(st_ar, p + ".post_attention_layernorm.weight", (void**)&L.post_norm) != 0 ||
            load_qlinear(st_ar, p + ".mlp.gate_up_proj", L.gate_up, kGateUpDim, kHidden) != 0 ||
            load_qlinear(st_ar, p + ".mlp.down_proj", L.down_proj, kHidden, kFfn) != 0) {
            halo_yue2_destroy(e);
            return nullptr;
        }
    }

    // Load NAR weights
    if (load_raw_gpu(st_nar, "vae2llm.weight", (void**)&e->vae2llm_w) != 0 ||
        load_raw_gpu(st_nar, "vae2llm.bias", (void**)&e->vae2llm_b) != 0 ||
        load_raw_gpu(st_nar, "llm2vae.weight", (void**)&e->llm2vae_w) != 0 ||
        load_raw_gpu(st_nar, "llm2vae.bias", (void**)&e->llm2vae_b) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.0.weight", (void**)&e->time_w0) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.0.bias", (void**)&e->time_b0) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.2.weight", (void**)&e->time_w2) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.2.bias", (void**)&e->time_b2) != 0 ||
        load_raw_gpu(st_nar, "latent_pos_embed.pe", (void**)&e->latent_pe) != 0) {
        halo_yue2_destroy(e);
        return nullptr;
    }
    for (int l = 0; l < kLayers; ++l) {
        std::string p = "model.layers." + std::to_string(l);
        auto& L = e->nar_layers[l];
        if (load_raw_gpu(st_nar, p + ".nar_input_layernorm.weight", (void**)&L.in_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.qkv_proj.weight", (void**)&L.qkv) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.q_norm.weight", (void**)&L.q_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.k_norm.weight", (void**)&L.k_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.o_proj.weight", (void**)&L.o_proj) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_pre_mlp_layernorm.weight", (void**)&L.pre_mlp_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_mlp.gate_up_proj.weight", (void**)&L.gate_up) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_mlp.down_proj.weight", (void**)&L.down_proj) != 0) {
            halo_yue2_destroy(e);
            return nullptr;
        }
    }
    return e;
}

void halo_yue2_destroy(HaloYue2Engine* e) {
    if (!e) return;
    e->invalidate_graph();
    if (e->final_norm) (void)hipFree(e->final_norm);
    free_qlinear(e->lm_head);
    for (int l = 0; l < kLayers; ++l) {
        auto& A = e->ar_layers[l];
        if (A.in_norm) (void)hipFree(A.in_norm);
        free_qlinear(A.qkv);
        if (A.q_norm) (void)hipFree(A.q_norm);
        if (A.k_norm) (void)hipFree(A.k_norm);
        free_qlinear(A.o_proj);
        if (A.post_norm) (void)hipFree(A.post_norm);
        free_qlinear(A.gate_up);
        free_qlinear(A.down_proj);

        auto& N = e->nar_layers[l];
        if (N.in_norm) (void)hipFree(N.in_norm);
        if (N.qkv) (void)hipFree(N.qkv);
        if (N.q_norm) (void)hipFree(N.q_norm);
        if (N.k_norm) (void)hipFree(N.k_norm);
        if (N.o_proj) (void)hipFree(N.o_proj);
        if (N.pre_mlp_norm) (void)hipFree(N.pre_mlp_norm);
        if (N.gate_up) (void)hipFree(N.gate_up);
        if (N.down_proj) (void)hipFree(N.down_proj);
    }
    auto f = [](void* p) { if (p) (void)hipFree(p); };
    f(e->vae2llm_w); f(e->vae2llm_b); f(e->llm2vae_w); f(e->llm2vae_b);
    f(e->time_w0); f(e->time_b0); f(e->time_w2); f(e->time_b2); f(e->latent_pe);
    f(e->k_cache); f(e->v_cache); f(e->d_dequant);
    f(e->d_h); f(e->d_norm); f(e->d_qkv); f(e->d_q); f(e->d_k); f(e->d_v);
    f(e->d_attn); f(e->d_gate_up); f(e->d_mlp);
    f(e->d_logits_bf16); f(e->d_logits); f(e->d_gqa_part_o); f(e->d_gqa_part_m); f(e->d_gqa_part_l); f(e->d_tok_id); f(e->d_pos); f(e->d_ids_buf);
    f(e->d_t_sin); f(e->d_t_h); f(e->d_t_emb);
    f(e->d_x_nar); f(e->d_vel_bf16); f(e->d_state); f(e->d_mid); f(e->d_vel);
    f(e->d_q_bh); f(e->d_k_bh); f(e->d_v_bh); f(e->d_o_bh);
    f(e->d_attn_scores); f(e->d_attn_probs);
    f(e->lt_ws);
    if (e->lt) (void)hipblasLtDestroy(e->lt);
    if (e->stream) (void)hipStreamDestroy(e->stream);
    delete e;
}

int halo_yue2_reset(HaloYue2Engine* e) {
    if (!e) return -1;
    return 0;
}

int halo_yue2_set_vocab_range(HaloYue2Engine* e, int start, int count) {
    if (!e || start < 0 || count <= 0 || start + count > kVocab) return -1;
    e->vocab_start = start;
    e->vocab_count = count;
    return 0;
}

int halo_yue2_prefill(HaloYue2Engine* e, const int32_t* token_ids, int length) {
    if (!e || !token_ids) return -1;
    return e->ar_prefill_internal(token_ids, length, true);
}

int halo_yue2_decode_step(HaloYue2Engine* e, int32_t token_id, int position) {
    if (!e || position < 0 || position >= e->max_ctx) return -1;
    if (!e->dec_exec || e->graph_vocab_start != e->vocab_start || e->graph_vocab_count != e->vocab_count) {
        if (e->capture_decode_graph() != 0) return -1;
    }
    int tid = (token_id >= 0 && token_id < kVocab) ? token_id : 0;
    Y2_HIP_CHECK(hipMemcpyAsync(e->d_h, e->embed_mmap + (size_t)tid * kHidden,
                                (size_t)kHidden * sizeof(hip_bfloat16), hipMemcpyHostToDevice, e->stream));
    Y2_HIP_CHECK(hipMemcpyAsync(e->d_pos, &position, sizeof(int32_t), hipMemcpyHostToDevice, e->stream));
    Y2_HIP_CHECK(hipGraphLaunch(e->dec_exec, e->stream));
    return 0;
}

int halo_yue2_copy_logits(HaloYue2Engine* e, float* host_logits, int capacity) {
    if (!e || !host_logits || capacity < e->vocab_count) return -1;
    Y2_HIP_CHECK(hipMemcpyAsync(host_logits, e->d_logits, (size_t)e->vocab_count * sizeof(float), hipMemcpyDeviceToHost, e->stream));
    Y2_HIP_CHECK(hipStreamSynchronize(e->stream));
    return 0;
}

int halo_yue2_nar_synthesize(HaloYue2Engine* e,
                             const int32_t* ar_tokens, int ar_length,
                             const float* noise, int frames, int steps,
                             int nar_cond_end, float* latents) {
    if (!e || !ar_tokens || ar_length <= 0 || !noise || frames <= 0 || !latents) return -1;
    if (steps <= 0) steps = 16;
    const int N_nar = frames + 2;
    if (ar_length + N_nar > 24576 || ar_length > e->max_ctx) return -1;
    if (e->ensure_seq((size_t)std::max(ar_length, N_nar)) != 0) return -1;
    if (e->ensure_nar((size_t)frames) != 0) return -1;

    // Step 1: One AR prefill populating k_cache/v_cache [0..ar_length)
    if (e->ar_prefill_internal(ar_tokens, ar_length, false) != 0) return -1;
    // Note: ar_prefill_internal may have resized seq buffers; make sure d_h etc. cover N_nar too!
    if (e->ensure_seq((size_t)std::max(ar_length, N_nar)) != 0) return -1;
    int visible_ar = (nar_cond_end > 0 && nar_cond_end < ar_length) ? nar_cond_end : ar_length;

    // Step 2: Upload initial noise -> d_state
    const size_t n_lat = (size_t)frames * kLatentDim;
    Y2_HIP_CHECK(hipMemcpyAsync(e->d_state, noise, n_lat * sizeof(float), hipMemcpyHostToDevice, e->stream));

    // Step 3: Midpoint ODE solver (exact match to CachedNAR.solve)
    const double dt = 1.0 / (double)steps;
    const int blk = 256;
    const int grd = (int)((n_lat + blk - 1) / blk);
    for (int s = 0; s < steps; ++s) {
        double t = 1.0 - (double)s * dt;
        float raw = (float)clamped_logit(t);
        if (e->nar_velocity_eval(e->d_state, raw, ar_length, visible_ar, frames, e->d_vel) != 0) return -1;
        hipLaunchKernelGGL(y2_axpy_f32_kernel, dim3(grd), dim3(blk), 0, e->stream,
                           e->d_state, e->d_vel, e->d_mid, (float)(-0.5 * dt), n_lat);
        float raw_mid = (float)clamped_logit(t - 0.5 * dt);
        if (e->nar_velocity_eval(e->d_mid, raw_mid, ar_length, visible_ar, frames, e->d_vel) != 0) return -1;
        hipLaunchKernelGGL(y2_axpy_f32_kernel, dim3(grd), dim3(blk), 0, e->stream,
                           e->d_state, e->d_vel, e->d_state, (float)(-dt), n_lat);
    }

    Y2_HIP_CHECK(hipMemcpyAsync(latents, e->d_state, n_lat * sizeof(float), hipMemcpyDeviceToHost, e->stream));
    Y2_HIP_CHECK(hipStreamSynchronize(e->stream));
    return 0;
}

const char* halo_yue2_last_error(const HaloYue2Engine* e) {
    return (e && !e->last_err.empty()) ? e->last_err.c_str() : "";
}

} // extern "C"
