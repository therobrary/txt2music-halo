// High-Precision Strix Halo (gfx1151) 24-Layer Bidirectional Flow-Matching DiT + AB3 Solver
// - Native BF16 hipBLASLt GEMM (v_wmma_f32_16x16x16_bf16 = 59.4 TFLOPS) with cached GemmPlans
// - Precomputed constant conditioning embeddings across all 16 NFE steps
// - 32 KiB LDS-resident 2-block-per-head FP32 Gated DeltaNet (32 blocks on 40 CUs, zero global state traffic)
// - Bidirectional GQA FlashAttention-2 (8 Q / 2 KV heads, head_dim=256, online softmax + sigmoid output gate)
// - Layers 18-23 refiner 16-key cross-attention
// - Exact FP32 AB3 16-NFE flow-ODE solver matching upstream dit_sampling.py

#include "halo_dit.h"
#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kNumLayers = 24;
constexpr int kHidden = 2048;
constexpr int kInter = 6144;
constexpr int kTextDim = 1024;
constexpr int kLatentDim = 128;
constexpr int kMusicDim = 512;
constexpr int kQHeads = 8;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 256;
constexpr int kGdnHeads = 16;
constexpr int kGdnDim = 128;
constexpr float kRmsEps = 1.0e-6f;
constexpr float kRopeTheta = 10000000.0f;

__device__ __forceinline__ float bf16f(const hip_bfloat16 x) { return static_cast<float>(x); }

// ---------------------------------------------------------------------------
// Cached hipBLASLt BF16 GEMM (FP32 accumulate):
//   nt = true:  C[M, N] = A[M, K] @ B[N, K]^T
//   nt = false: C[M, N] = A[M, K] @ B[K, N]
// ---------------------------------------------------------------------------
struct DitGemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t layoutB = nullptr;
    hipblasLtMatrixLayout_t layoutA = nullptr;
    hipblasLtMatrixLayout_t layoutC = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};

uint64_t plan_key(int M, int N, int K, bool nt) {
    return (static_cast<uint64_t>(M) << 40) ^ (static_cast<uint64_t>(N) << 20) ^
           static_cast<uint64_t>(K) ^ (nt ? (1ULL << 63) : 0ULL);
}

void gemm_bf16(hipblasLtHandle_t handle, std::unordered_map<uint64_t, DitGemmPlan>& cache,
               void* ws, size_t ws_sz,
               const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C,
               int M, int N, int K, bool nt, hipStream_t stream) {
    const uint64_t key = plan_key(M, N, K, nt);
    auto it = cache.find(key);
    if (it == cache.end()) {
        DitGemmPlan p{};
        hipblasOperation_t opA = nt ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        hipblasOperation_t opB = HIPBLAS_OP_N;
        hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

        // Column-major view:
        //   nt=true:  B_rm[N,K] = B_cm[K,N], op(B_cm)=B_cm^T[N,K]
        //   nt=false: B_rm[K,N] = B_cm[N,K], op(B_cm)=B_cm[N,K]
        if (nt) {
            hipblasLtMatrixLayoutCreate(&p.layoutB, HIP_R_16BF, K, N, K);
        } else {
            hipblasLtMatrixLayoutCreate(&p.layoutB, HIP_R_16BF, N, K, N);
        }
        hipblasLtMatrixLayoutCreate(&p.layoutA, HIP_R_16BF, K, M, K);
        hipblasLtMatrixLayoutCreate(&p.layoutC, HIP_R_16BF, N, M, N);

        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &ws_sz, sizeof(ws_sz));
        hipblasLtMatmulHeuristicResult_t heur;
        int ret = 0;
        hipblasLtMatmulAlgoGetHeuristic(handle, p.desc, p.layoutB, p.layoutA, p.layoutC, p.layoutC,
                                        pref, 1, &heur, &ret);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            std::fprintf(stderr, "DiT hipBLASLt: no heuristic for M=%d N=%d K=%d nt=%d\n", M, N, K, nt ? 1 : 0);
            std::exit(1);
        }
        p.algo = heur.algo;
        it = cache.emplace(key, p).first;
    }
    const DitGemmPlan& p = it->second;
    const float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t st = hipblasLtMatmul(handle, p.desc, &alpha, B, p.layoutB, A, p.layoutA,
                                         &beta, C, p.layoutC, C, p.layoutC,
                                         &p.algo, ws, ws_sz, stream);
    if (st != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "DiT hipBLASLtMatmul failed (%d) for M=%d N=%d K=%d\n",
                     static_cast<int>(st), M, N, K);
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Core DiT HIP Kernels
// ---------------------------------------------------------------------------

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, hip_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = hip_bfloat16(src[i]);
}

__global__ void bf16_to_f32_kernel(const hip_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16f(src[i]);
}

__global__ void add_bias_bf16_kernel(hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ bias,
                                     int rows, int cols) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * cols) return;
    const int c = static_cast<int>(i % cols);
    x[i] = hip_bfloat16(bf16f(x[i]) + bf16f(bias[c]));
}

__global__ void add_bias_silu_bf16_kernel(hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ bias,
                                          int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float v = bf16f(x[c]) + bf16f(bias[c]);
    x[c] = hip_bfloat16(v / (1.0f + expf(-v)));
}

__global__ void add_inplace_bf16_kernel(hip_bfloat16* __restrict__ a, const hip_bfloat16* __restrict__ b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = hip_bfloat16(bf16f(a[i]) + bf16f(b[i]));
}

// Centered RMSNorm: y = (x * rsqrt(mean(x^2) + eps)) * (1 + weight)
__global__ void rmsnorm_bf16_kernel(const hip_bfloat16* __restrict__ x,
                                    const hip_bfloat16* __restrict__ weight,
                                    hip_bfloat16* __restrict__ y, int rows, int width) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float partial[256];
    const hip_bfloat16* xr = x + static_cast<size_t>(row) * width;
    hip_bfloat16* yr = y + static_cast<size_t>(row) * width;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = bf16f(xr[c]);
        acc += v * v;
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / static_cast<float>(width) + kRmsEps);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        yr[c] = hip_bfloat16(bf16f(xr[c]) * inv * (1.0f + bf16f(weight[c])));
    }
}

// SwiGLU on fused gate_up[rows, 2 * inter] -> out[rows, inter]
// Row layout: [gate(inter), up(inter)]
__global__ void swiglu_rows_bf16_kernel(const hip_bfloat16* __restrict__ gate_up,
                                        hip_bfloat16* __restrict__ out,
                                        int rows, int inter) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * inter;
    if (i >= total) return;
    const int r = static_cast<int>(i / inter);
    const int c = static_cast<int>(i % inter);
    const hip_bfloat16* row = gate_up + static_cast<size_t>(r) * (2 * inter);
    const float g = bf16f(row[c]);
    const float u = bf16f(row[inter + c]);
    out[i] = hip_bfloat16((g / (1.0f + expf(-g))) * u);
}

// Reverse rows of [N, C] BF16 (used for odd-layer bidirectional GDN involution)
__global__ void reverse_rows_bf16_kernel(const hip_bfloat16* __restrict__ src,
                                         hip_bfloat16* __restrict__ dst, int N, int C) {
    const int C8 = C >> 3;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total8 = static_cast<size_t>(N) * C8;
    if (i >= total8) return;
    const int c8 = static_cast<int>(i % C8);
    const int r = static_cast<int>(i / C8);
    const int rr = (N - 1) - r;
    reinterpret_cast<uint4*>(dst)[static_cast<size_t>(rr) * C8 + c8] =
        reinterpret_cast<const uint4*>(src)[i];
}

// Reverse rows of [N, C] FP32 (for reversing raw post-conv query q on odd refiner layers)
__global__ void reverse_rows_f32_kernel(const float* __restrict__ src,
                                        float* __restrict__ dst, int N, int C) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * C;
    if (i >= total) return;
    const int c = static_cast<int>(i % C);
    const int r = static_cast<int>(i / C);
    dst[static_cast<size_t>((N - 1) - r) * C + c] = src[i];
}

// Full-sequence causal depthwise conv1d (K=4, left-pad=3) + SiLU on qkvzba[N, 8224]
// Extracts q[N, 2048], k[N, 2048], v[N, 2048] (FP32) from qkv[0..6143],
// and z[N, 2048] (BF16), decay[N, 16] (FP32), beta[N, 16] (FP32) from [6144..8223].
__global__ void gdn_prep_conv1d_kernel(
    const hip_bfloat16* __restrict__ qkvzba,  // [N, 8224]
    const hip_bfloat16* __restrict__ conv_w,  // [6144, 4]
    const float* __restrict__ a_log,          // [16]
    const float* __restrict__ dt_bias,        // [16]
    float* __restrict__ q_out,                // [N, 2048]
    float* __restrict__ k_out,                // [N, 2048]
    float* __restrict__ v_out,                // [N, 2048]
    hip_bfloat16* __restrict__ z_out,         // [N, 2048]
    float* __restrict__ decay_out,            // [N, 16]
    float* __restrict__ beta_out,             // [N, 16]
    int N) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * 6144;
    if (i < total) {
        const int ch = static_cast<int>(i % 6144);
        const int t = static_cast<int>(i / 6144);
        const hip_bfloat16* w = conv_w + static_cast<size_t>(ch) * 4;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int src_t = t - 3 + k;
            if (src_t >= 0) {
                acc += bf16f(w[k]) * bf16f(qkvzba[static_cast<size_t>(src_t) * 8224 + ch]);
            }
        }
        const float y = acc / (1.0f + expf(-acc));  // SiLU
        if (ch < 2048) {
            q_out[static_cast<size_t>(t) * 2048 + ch] = y;
        } else if (ch < 4096) {
            k_out[static_cast<size_t>(t) * 2048 + (ch - 2048)] = y;
        } else {
            v_out[static_cast<size_t>(t) * 2048 + (ch - 4096)] = y;
        }
        // Piggyback z copy on first 2048 channels and g/beta on first 16 channels
        if (ch < 2048) {
            z_out[static_cast<size_t>(t) * 2048 + ch] = qkvzba[static_cast<size_t>(t) * 8224 + 6144 + ch];
        }
        if (ch < 16) {
            const float b_val = bf16f(qkvzba[static_cast<size_t>(t) * 8224 + 6144 + 2048 + ch]);
            const float a_val = bf16f(qkvzba[static_cast<size_t>(t) * 8224 + 6144 + 2048 + 16 + ch]);
            const float x = a_val + dt_bias[ch];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            decay_out[static_cast<size_t>(t) * 16 + ch] = expf(-expf(a_log[ch]) * sp);
            beta_out[static_cast<size_t>(t) * 16 + ch] = 1.0f / (1.0f + expf(-b_val));
        }
    }
}

// L2-normalize q (with 1/sqrt(128) scale) and k per (t, head), writing into q_normed, k_normed.
// Keeps raw q untouched for refiner layers 18..23!
// Grid = (N, 16), Block = 128.
__global__ void gdn_l2norm_qk_kernel(const float* __restrict__ q_raw,
                                     const float* __restrict__ k_raw,
                                     float* __restrict__ q_normed,
                                     float* __restrict__ k_normed,
                                     int N) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= N || h >= 16 || d >= 128) return;
    const size_t idx = (static_cast<size_t>(t) * 16 + h) * 128 + d;
    const float qv = q_raw[idx];
    const float kv = k_raw[idx];

    __shared__ float sq[128], sk[128];
    sq[d] = qv * qv;
    sk[d] = kv * kv;
    __syncthreads();
    for (int s = 64; s; s >>= 1) {
        if (d < s) { sq[d] += sq[d + s]; sk[d] += sk[d + s]; }
        __syncthreads();
    }
    q_normed[idx] = qv * rsqrtf(sq[0] + kRmsEps) * rsqrtf(128.0f);
    k_normed[idx] = kv * rsqrtf(sk[0] + kRmsEps);
}

// Ultra-fast 1-wave32 Register-Resident FP32 Gated DeltaNet scan!
// Grid = 64 blocks (16 heads * 4 tiles of 32 value-columns), Block = 32 threads (1 wave32).
// ZERO __syncthreads() and ZERO LDS traffic for the 128x128 state matrix:
// each lane holds its 128-element state column in VGPRs (128 floats = 128 VGPRs, fits in 256 VGPRs/lane).
__global__ void __launch_bounds__(32) gdn_scan_lds32k_kernel(
    const float* __restrict__ q,      // [N, 16, 128] (L2-normed + scaled)
    const float* __restrict__ k,      // [N, 16, 128] (L2-normed)
    const float* __restrict__ v,      // [N, 16, 128]
    const float* __restrict__ decay,  // [N, 16] = exp(g)
    const float* __restrict__ beta,   // [N, 16]
    float* __restrict__ y_out,        // [N, 16, 128]
    int N) {
    const int head = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    const int lane = threadIdx.x;  // 0..31 (single wave32!)
    const int col = tile * 32 + lane;

    float st[128];
    #pragma unroll
    for (int r = 0; r < 128; ++r) st[r] = 0.0f;

    __shared__ float s_k[128];
    __shared__ float s_q[128];

    for (int t = 0; t < N; ++t) {
        const size_t base = (static_cast<size_t>(t) * 16 + head) * 128;
        // Coalesced float4 loads: 32 lanes * 4 floats = 128 floats in 1 instruction!
        reinterpret_cast<float4*>(s_k)[lane] = reinterpret_cast<const float4*>(k + base)[lane];
        reinterpret_cast<float4*>(s_q)[lane] = reinterpret_cast<const float4*>(q + base)[lane];
        __builtin_amdgcn_wave_barrier();

        const float dec = decay[static_cast<size_t>(t) * 16 + head];
        const float b = beta[static_cast<size_t>(t) * 16 + head];

        float mem = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            st[r] *= dec;
            mem = fmaf(st[r], s_k[r], mem);
        }
        const float delta = (v[base + col] - mem) * b;
        float out_v = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) {
            st[r] = fmaf(s_k[r], delta, st[r]);
            out_v = fmaf(st[r], s_q[r], out_v);
        }
        y_out[base + col] = out_v;
    }
}

// Qwen3_5RMSNormGated on y[N, 16, 128] FP32 with norm_w[128] BF16 and z[N, 16, 128] BF16 -> out[N, 2048] BF16
// Grid = (N, 16), Block = 128.
__global__ void gdn_rmsnorm_gated_kernel(const float* __restrict__ y,
                                         const hip_bfloat16* __restrict__ z,
                                         const hip_bfloat16* __restrict__ norm_w,
                                         hip_bfloat16* __restrict__ out, int N) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= N || h >= 16 || d >= 128) return;
    const size_t idx = (static_cast<size_t>(t) * 16 + h) * 128 + d;
    const float yv = y[idx];
    __shared__ float sq[128];
    sq[d] = yv * yv;
    __syncthreads();
    for (int s = 64; s; s >>= 1) {
        if (d < s) sq[d] += sq[d + s];
        __syncthreads();
    }
    const float zv = bf16f(z[idx]);
    const float silu_z = zv / (1.0f + expf(-zv));
    out[idx] = hip_bfloat16(yv * rsqrtf(sq[0] / 128.0f + kRmsEps) * bf16f(norm_w[d]) * silu_z);
}

// Full-attention QKV split + centered QK-RMSNorm (1+weight) + partial RoPE (first 64 dims)
// Input qkv[N, 5120] -> q[N, 8, 256], gate[N, 8, 256], k[N, 2, 256], v[N, 2, 256]
// Grid = (N, 10), Block = 256.
__global__ void full_attn_prep_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ gate_out,
    hip_bfloat16* __restrict__ k_out,
    hip_bfloat16* __restrict__ v_out,
    int N) {
    const int t = blockIdx.x;
    const int blk = blockIdx.y;  // 0..7 = Q, 8..9 = KV
    const int d = threadIdx.x;   // 0..255
    if (t >= N) return;

    __shared__ float s_vec[256];
    __shared__ float s_sum[256];

    const hip_bfloat16* row = qkv + static_cast<size_t>(t) * 5120;
    float val = 0.0f;
    const hip_bfloat16* nw = nullptr;
    if (blk < kQHeads) {
        const hip_bfloat16* sq = row + blk * 512;
        val = bf16f(sq[d]);
        gate_out[(static_cast<size_t>(t) * kQHeads + blk) * 256 + d] = sq[256 + d];
        nw = q_norm_w;
    } else {
        const int kvh = blk - kQHeads;
        val = bf16f(row[4096 + kvh * 256 + d]);
        v_out[(static_cast<size_t>(t) * kKvHeads + kvh) * 256 + d] = row[4096 + 512 + kvh * 256 + d];
        nw = k_norm_w;
    }

    s_sum[d] = val * val;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (d < s) s_sum[d] += s_sum[d + s];
        __syncthreads();
    }
    const float normed = val * rsqrtf(s_sum[0] / 256.0f + kRmsEps) * (1.0f + bf16f(nw[d]));
    s_vec[d] = normed;
    __syncthreads();

    float out_v = normed;
    if (d < 64) {
        const int pair = d & 31;
        const float freq = powf(kRopeTheta, -static_cast<float>(2 * pair) / 64.0f);
        const float ang = static_cast<float>(t) * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float a = s_vec[pair];
        const float b = s_vec[pair + 32];
        out_v = (d < 32) ? (a * cs - b * sn) : (b * cs + a * sn);
    }

    if (blk < kQHeads) {
        q_out[(static_cast<size_t>(t) * kQHeads + blk) * 256 + d] = hip_bfloat16(out_v);
    } else {
        const int kvh = blk - kQHeads;
        k_out[(static_cast<size_t>(t) * kKvHeads + kvh) * 256 + d] = hip_bfloat16(out_v);
    }
}

// Vectorized Wave32 Bidirectional GQA FlashAttention-2 with fused sigmoid(gate) epilogue!
// 1 block = 128 threads = 4 wave32s, each wave32 owns 1 query token i for head h.
// Each lane owns 8 consecutive head_dim elements (uint4 128-bit coalesced load).
// ZERO __syncthreads()! Uses wave32 __shfl_xor dot-product reduction + exp2f() hardware v_exp_f32!
__global__ void __launch_bounds__(128) bidir_gqa_flash_attn_kernel(
    const hip_bfloat16* __restrict__ q,     // [N, 8, 256]
    const hip_bfloat16* __restrict__ gate,  // [N, 8, 256]
    const hip_bfloat16* __restrict__ k,     // [N, 2, 256]
    const hip_bfloat16* __restrict__ v,     // [N, 2, 256]
    hip_bfloat16* __restrict__ out,         // [N, 8, 256]
    int N) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int i = blockIdx.x * 4 + warp;
    const int h = blockIdx.y;
    if (i >= N || h >= kQHeads) return;
    const int kvh = h >> 2;

    const size_t q_base8 = (static_cast<size_t>(i) * kQHeads + h) * 32 + lane;
    const uint4 q_pack = reinterpret_cast<const uint4*>(q)[q_base8];
    const hip_bfloat16* qp = reinterpret_cast<const hip_bfloat16*>(&q_pack);

    constexpr float kScaleLog2E = (1.0f / 16.0f) * 1.4426950408889634f;
    float qf[8];
    float acc[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        qf[u] = bf16f(qp[u]) * kScaleLog2E;
        acc[u] = 0.0f;
    }

    float m = -1.0e30f;
    float l = 0.0f;

    const uint4* k8 = reinterpret_cast<const uint4*>(k);
    const uint4* v8 = reinterpret_cast<const uint4*>(v);
    for (int j = 0; j < N; ++j) {
        const size_t kv_idx8 = (static_cast<size_t>(j) * kKvHeads + kvh) * 32 + lane;
        const uint4 kp = k8[kv_idx8];
        const uint4 vp = v8[kv_idx8];
        const hip_bfloat16* kh = reinterpret_cast<const hip_bfloat16*>(&kp);
        const hip_bfloat16* vh = reinterpret_cast<const hip_bfloat16*>(&vp);

        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) dot = fmaf(qf[u], bf16f(kh[u]), dot);
        for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);

        const float nm = fmaxf(m, dot);
        const float os = exp2f(m - nm);
        const float ns = exp2f(dot - nm);
        #pragma unroll
        for (int u = 0; u < 8; ++u) acc[u] = fmaf(ns, bf16f(vh[u]), acc[u] * os);
        l = l * os + ns;
        m = nm;
    }

    const uint4 g_pack = reinterpret_cast<const uint4*>(gate)[q_base8];
    const hip_bfloat16* gp = reinterpret_cast<const hip_bfloat16*>(&g_pack);
    const float inv_l = 1.0f / l;
    uint4 out_pack;
    hip_bfloat16* op = reinterpret_cast<hip_bfloat16*>(&out_pack);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float gv = bf16f(gp[u]);
        const float sig_g = 1.0f / (1.0f + expf(-gv));
        op[u] = hip_bfloat16((acc[u] * inv_l) * sig_g);
    }
    reinterpret_cast<uint4*>(out)[q_base8] = out_pack;
}

// Parallel Refiner 16-key cross-attention for audio rows [0..S-1]
// Template supports FP32 query (GDN layers: heads=16, width=128) and BF16 query (full-attn: heads=8, width=256).
// Grid = (S, heads), Block = width (128 or 256).
template <typename QType>
__global__ void refiner_cross_attn_kernel(
    const QType* __restrict__ audio_q,        // [S, heads, width]
    const hip_bfloat16* __restrict__ r_key,   // [16, 2048] -> [16, heads, width]
    const hip_bfloat16* __restrict__ r_val,   // [16, 2048] -> [16, heads, width]
    float r_scale,
    hip_bfloat16* __restrict__ mixed_audio,   // [S, 2048] (in-place += r_scale * update)
    int S, int heads, int width) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (row >= S || h >= heads || d >= width) return;

    const float qv = static_cast<float>(audio_q[(static_cast<size_t>(row) * heads + h) * width + d]);
    const float inv_sqrt_w = rsqrtf(static_cast<float>(width));

    __shared__ float red[256];
    __shared__ float scores[16];

    for (int j = 0; j < 16; ++j) {
        const float kv = bf16f(r_key[(static_cast<size_t>(j) * heads + h) * width + d]);
        red[d] = qv * kv;
        __syncthreads();
        for (int s = width >> 1; s; s >>= 1) {
            if (d < s) red[d] += red[d + s];
            __syncthreads();
        }
        if (d == 0) scores[j] = red[0] * inv_sqrt_w;
        __syncthreads();
    }
    if (d == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < 16; ++j) mx = fmaxf(mx, scores[j]);
        float sm = 0.0f;
        for (int j = 0; j < 16; ++j) { scores[j] = expf(scores[j] - mx); sm += scores[j]; }
        for (int j = 0; j < 16; ++j) scores[j] /= sm;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
        acc += scores[j] * bf16f(r_val[(static_cast<size_t>(j) * heads + h) * width + d]);
    }
    const size_t out_idx = (static_cast<size_t>(row) * heads + h) * width + d;
    mixed_audio[out_idx] = hip_bfloat16(bf16f(mixed_audio[out_idx]) + r_scale * acc);
}

// Build constant audio_4d tail [src_emb, mask_emb, time_emb] and music_embed lookup
__global__ void build_audio_const_kernel(
    const hip_bfloat16* __restrict__ src_emb,    // [S, 2048]
    const hip_bfloat16* __restrict__ mask_embed, // [2, 2048]
    const hip_bfloat16* __restrict__ time_embed, // [4096, 2048]
    hip_bfloat16* __restrict__ audio_4d,         // [S, 8192] (writes cols 2048..8191)
    int S) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(S) * kHidden;
    if (i >= total) return;
    const int c = static_cast<int>(i % kHidden);
    const int p = static_cast<int>(i / kHidden);
    const int mark = (p % 5 == 0) ? ((p / 5 + 1 < 4096) ? (p / 5 + 1) : 4095) : 0;
    hip_bfloat16* row = audio_4d + static_cast<size_t>(p) * 8192;
    row[2048 + c] = src_emb[i];
    row[4096 + c] = mask_embed[1 * kHidden + c];  // chunk_mask = 1 for all generated frames
    row[6144 + c] = time_embed[static_cast<size_t>(mark) * kHidden + c];
}

__global__ void copy_target_into_4d_kernel(const hip_bfloat16* __restrict__ target_emb,
                                           hip_bfloat16* __restrict__ audio_4d, int S) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(S) * kHidden;
    if (i >= total) return;
    const int c = static_cast<int>(i % kHidden);
    const int p = static_cast<int>(i / kHidden);
    audio_4d[static_cast<size_t>(p) * 8192 + c] = target_emb[i];
}

__global__ void lookup_music_embed_kernel(const hip_bfloat16* __restrict__ table,
                                          const int64_t* __restrict__ codes,
                                          hip_bfloat16* __restrict__ out, int S) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(S) * kMusicDim;
    if (i >= total) return;
    const int c = static_cast<int>(i % kMusicDim);
    const int p = static_cast<int>(i / kMusicDim);
    const int64_t tok = codes[p];
    out[i] = table[static_cast<size_t>(tok) * kMusicDim + c];
}

// Compute state = (1 - t) * x0 + t * eps in BF16 (and optionally write F32 state)
__global__ void blend_state_kernel(const float* __restrict__ x0, const float* __restrict__ eps,
                                   float t, hip_bfloat16* __restrict__ state_bf16,
                                   float* __restrict__ state_f32, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = (1.0f - t) * x0[i] + t * eps[i];
    if (state_f32) state_f32[i] = s;
    state_bf16[i] = hip_bfloat16(s);
}

__global__ void ode_update_kernel(const float* __restrict__ state_f32,
                                  const float* __restrict__ inc_f32,
                                  float t, float* __restrict__ x0, float* __restrict__ eps, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = state_f32[i];
    const float v = inc_f32[i];
    x0[i] = s - t * v;
    eps[i] = s + (1.0f - t) * v;
}

__global__ void ab_combine_kernel(const float* __restrict__ h0, const float* __restrict__ h1,
                                  const float* __restrict__ h2, float w0, float w1, float w2,
                                  float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = w0 * h0[i];
    if (h1) v += w1 * h1[i];
    if (h2) v += w2 * h2[i];
    out[i] = v;
}

// ---------------------------------------------------------------------------
// Weight structs
// ---------------------------------------------------------------------------
struct DitLayerWeights {
    bool is_full_attn = false;
    bool has_refiner = false;
    hip_bfloat16* in_norm = nullptr;
    hip_bfloat16* post_norm = nullptr;

    // GDN
    hip_bfloat16* in_proj_qkvzba = nullptr;  // [8224, 2048]
    hip_bfloat16* out_proj = nullptr;        // [2048, 2048]
    hip_bfloat16* conv1d_w = nullptr;        // [6144, 4]
    float* a_log = nullptr;                  // [16]
    float* dt_bias = nullptr;                // [16]
    hip_bfloat16* gdn_norm = nullptr;        // [128]

    // Full attention
    hip_bfloat16* qkv_proj = nullptr;        // [5120, 2048]
    hip_bfloat16* o_proj = nullptr;          // [2048, 2048]
    hip_bfloat16* q_norm = nullptr;          // [256]
    hip_bfloat16* k_norm = nullptr;          // [256]

    // Refiner (layers 18..23)
    hip_bfloat16* refiner_key = nullptr;     // [16, 2048]
    hip_bfloat16* refiner_val = nullptr;     // [16, 2048]
    float refiner_scale = 0.0f;

    // MLP
    hip_bfloat16* gate_up_proj = nullptr;    // [12288, 2048]
    hip_bfloat16* down_proj = nullptr;       // [2048, 6144]
};

template <typename T>
T* upload_dit(const HaloStFile& st, const std::string& name) {
    const HaloStTensorMeta* m = st.find(name);
    if (!m) {
        std::fprintf(stderr, "Missing DiT tensor: %s\n", name.c_str());
        return nullptr;
    }
    const size_t bytes = m->off1 - m->off0;
    T* d_ptr = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_ptr, bytes));
    HALO_HIP_CHECK(hipMemcpy(d_ptr, st.data_base + m->off0, bytes, hipMemcpyHostToDevice));
    return d_ptr;
}

std::vector<float> ab_weights(const std::vector<float>& nodes, float start, float end) {
    const double mid = 0.5 * (start + end);
    const double half = 0.5 * (start - end);
    const double pts[2] = {mid - half / std::sqrt(3.0), mid + half / std::sqrt(3.0)};
    std::vector<float> w(nodes.size(), 0.0f);
    for (size_t i = 0; i < nodes.size(); ++i) {
        double sum = 0.0;
        for (double x : pts) {
            double val = 1.0;
            for (size_t j = 0; j < nodes.size(); ++j) {
                if (j != i) val *= (x - nodes[j]) / (nodes[i] - nodes[j]);
            }
            sum += val;
        }
        w[i] = static_cast<float>(0.5 * sum);
    }
    return w;
}

}  // namespace

struct HaloDitEngine {
    hipStream_t stream = nullptr;
    hipblasLtHandle_t blas = nullptr;
    std::unordered_map<uint64_t, DitGemmPlan> gemm_cache;
    void* blas_ws = nullptr;
    size_t blas_ws_sz = 32 * 1024 * 1024;

    // Embeddings & projections
    hip_bfloat16* target_proj_w = nullptr;     // [2048, 128]
    hip_bfloat16* target_proj_b = nullptr;     // [2048]
    hip_bfloat16* src_proj_w = nullptr;        // [2048, 128]
    hip_bfloat16* src_proj_b = nullptr;        // [2048]
    hip_bfloat16* proj_in_w = nullptr;         // [2048, 8192]
    hip_bfloat16* proj_in_b = nullptr;         // [2048]
    hip_bfloat16* proj_out_w = nullptr;        // [2048, 2048] (ConvTranspose1d: used non-transposed!)
    hip_bfloat16* proj_out_b = nullptr;        // [2048]
    hip_bfloat16* prompt_proj_w = nullptr;     // [2048, 1024]
    hip_bfloat16* prompt_proj_b = nullptr;     // [2048]
    hip_bfloat16* lyric_proj_w = nullptr;      // [2048, 1024]
    hip_bfloat16* lyric_proj_b = nullptr;      // [2048]
    hip_bfloat16* flow_head_w = nullptr;       // [128, 2048]
    hip_bfloat16* flow_head_b = nullptr;       // [128]
    hip_bfloat16* t_mlp0_w = nullptr;          // [2048, 256]
    hip_bfloat16* t_mlp0_b = nullptr;          // [2048]
    hip_bfloat16* t_mlp2_w = nullptr;          // [2048, 2048]
    hip_bfloat16* t_mlp2_b = nullptr;          // [2048]
    hip_bfloat16* mask_embed = nullptr;        // [2, 2048]
    hip_bfloat16* time_embed = nullptr;        // [4096, 2048]
    hip_bfloat16* music_embed = nullptr;       // [32768, 512]
    hip_bfloat16* music_proj_w = nullptr;      // [2048, 512]
    hip_bfloat16* vocal_null = nullptr;        // [1, 2048]
    hip_bfloat16* final_norm = nullptr;        // [2048]
    float* silence_latents = nullptr;          // [10000, 128]
    DitLayerWeights layers[kNumLayers]{};

    // Scratch buffers (resized lazily for max N seen)
    int alloc_N = 0;
    int alloc_S = 0;
    hip_bfloat16* d_hidden = nullptr;          // [N, 2048]
    hip_bfloat16* d_norm = nullptr;            // [N, 2048]
    hip_bfloat16* d_rev = nullptr;             // [N, 2048]
    hip_bfloat16* d_mixed = nullptr;           // [N, 2048]
    hip_bfloat16* d_proj_big = nullptr;        // [N, 12288]
    hip_bfloat16* d_mlp_mid = nullptr;         // [N, 6144]
    hip_bfloat16* d_attn_out = nullptr;        // [N, 2048]
    hip_bfloat16* d_q_bf16 = nullptr;          // [N, 2048]
    hip_bfloat16* d_gate_bf16 = nullptr;       // [N, 2048]
    hip_bfloat16* d_k_bf16 = nullptr;          // [N, 512]
    hip_bfloat16* d_v_bf16 = nullptr;          // [N, 512]
    hip_bfloat16* d_z_bf16 = nullptr;          // [N, 2048]
    float* d_q_raw = nullptr;                  // [N, 2048]
    float* d_q_rev = nullptr;                  // [N, 2048]
    float* d_k_raw = nullptr;                  // [N, 2048]
    float* d_v_raw = nullptr;                  // [N, 2048]
    float* d_q_norm = nullptr;                 // [N, 2048]
    float* d_k_norm = nullptr;                 // [N, 2048]
    float* d_gdn_y = nullptr;                  // [N, 2048]
    float* d_decay = nullptr;                  // [N, 16]
    float* d_beta = nullptr;                   // [N, 16]

    // Audio / ODE scratch (sized for S)
    hip_bfloat16* d_audio_4d = nullptr;        // [S, 8192]
    hip_bfloat16* d_target_emb = nullptr;      // [S, 2048]
    hip_bfloat16* d_music_h = nullptr;         // [S, 2048]
    hip_bfloat16* d_music_e = nullptr;         // [S, 512]
    hip_bfloat16* d_state_bf16 = nullptr;      // [S, 128]
    hip_bfloat16* d_vel_bf16 = nullptr;        // [S, 128]
    hip_bfloat16* d_t_freq = nullptr;          // [256]
    hip_bfloat16* d_t_mid = nullptr;           // [2048]
    hip_bfloat16* d_t_h = nullptr;             // [2048]
    hip_bfloat16* d_prompt_h = nullptr;        // [N, 2048] (upper bound)
    hip_bfloat16* d_lyric_h = nullptr;         // [N, 2048]
    float* d_x0 = nullptr;                     // [S, 128]
    float* d_eps = nullptr;                    // [S, 128]
    float* d_state_f32 = nullptr;              // [S, 128]
    float* d_inc_f32 = nullptr;                // [S, 128]
    float* d_hist[3] = {nullptr, nullptr, nullptr};  // [S, 128] each

    void ensure_scratch(int N, int S) {
        if (N <= alloc_N && S <= alloc_S) return;
        free_scratch();
        alloc_N = N;
        alloc_S = S;
        const size_t nH = static_cast<size_t>(N) * kHidden;
        HALO_HIP_CHECK(hipMalloc(&d_hidden, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_norm, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_rev, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_mixed, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_proj_big, static_cast<size_t>(N) * 12288 * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_mlp_mid, static_cast<size_t>(N) * kInter * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_attn_out, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_q_bf16, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_gate_bf16, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_k_bf16, static_cast<size_t>(N) * 512 * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_v_bf16, static_cast<size_t>(N) * 512 * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_z_bf16, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_q_raw, nH * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_q_rev, nH * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_k_raw, nH * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_v_raw, nH * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_q_norm, nH * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_k_norm, nH * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_gdn_y, nH * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_decay, static_cast<size_t>(N) * 16 * sizeof(float)));
        HALO_HIP_CHECK(hipMalloc(&d_beta, static_cast<size_t>(N) * 16 * sizeof(float)));

        HALO_HIP_CHECK(hipMalloc(&d_audio_4d, static_cast<size_t>(S) * 8192 * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_target_emb, static_cast<size_t>(S) * kHidden * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_music_h, static_cast<size_t>(S) * kHidden * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_music_e, static_cast<size_t>(S) * kMusicDim * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_state_bf16, static_cast<size_t>(S) * kLatentDim * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_vel_bf16, static_cast<size_t>(S) * kLatentDim * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_t_freq, 256 * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_t_mid, kHidden * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_t_h, kHidden * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_prompt_h, nH * sizeof(hip_bfloat16)));
        HALO_HIP_CHECK(hipMalloc(&d_lyric_h, nH * sizeof(hip_bfloat16)));
        const size_t lat_bytes = static_cast<size_t>(S) * kLatentDim * sizeof(float);
        HALO_HIP_CHECK(hipMalloc(&d_x0, lat_bytes));
        HALO_HIP_CHECK(hipMalloc(&d_eps, lat_bytes));
        HALO_HIP_CHECK(hipMalloc(&d_state_f32, lat_bytes));
        HALO_HIP_CHECK(hipMalloc(&d_inc_f32, lat_bytes));
        for (int i = 0; i < 3; ++i) HALO_HIP_CHECK(hipMalloc(&d_hist[i], lat_bytes));
    }

    void free_scratch() {
        auto cf = [](auto*& p) { if (p) { hipFree(p); p = nullptr; } };
        cf(d_hidden); cf(d_norm); cf(d_rev); cf(d_mixed); cf(d_proj_big); cf(d_mlp_mid);
        cf(d_attn_out); cf(d_q_bf16); cf(d_gate_bf16); cf(d_k_bf16); cf(d_v_bf16); cf(d_z_bf16);
        cf(d_q_raw); cf(d_q_rev); cf(d_k_raw); cf(d_v_raw); cf(d_q_norm); cf(d_k_norm);
        cf(d_gdn_y); cf(d_decay); cf(d_beta);
        cf(d_audio_4d); cf(d_target_emb); cf(d_music_h); cf(d_music_e); cf(d_state_bf16); cf(d_vel_bf16);
        cf(d_t_freq); cf(d_t_mid); cf(d_t_h); cf(d_prompt_h); cf(d_lyric_h);
        cf(d_x0); cf(d_eps); cf(d_state_f32); cf(d_inc_f32);
        for (int i = 0; i < 3; ++i) cf(d_hist[i]);
        alloc_N = alloc_S = 0;
    }

    // Run one NFE forward: d_state_bf16 [S, 128] at time `raw_t` -> vel_out [S, 128] FP32
    void forward_nfe(float raw_t, int P, int L, int S, float* vel_out) {
        const int audio_start = P + L + 2;
        const int N = audio_start + S;

        // 1. Timestep embedding [1, 2048]
        hip_bfloat16 h_tfreq[256];
        for (int i = 0; i < 128; ++i) {
            const float freq = std::exp(-std::log(10000.0f) * static_cast<float>(i) / 128.0f);
            const float ang = raw_t * freq;
            h_tfreq[i] = hip_bfloat16(std::cos(ang));
            h_tfreq[128 + i] = hip_bfloat16(std::sin(ang));
        }
        HALO_HIP_CHECK(hipMemcpyAsync(d_t_freq, h_tfreq, sizeof(h_tfreq), hipMemcpyHostToDevice, stream));
        gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_t_freq, t_mlp0_w, d_t_mid, 1, kHidden, 256, true, stream);
        add_bias_silu_bf16_kernel<<<(kHidden + 255) / 256, 256, 0, stream>>>(d_t_mid, t_mlp0_b, kHidden);
        gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_t_mid, t_mlp2_w, d_t_h, 1, kHidden, kHidden, true, stream);
        add_bias_bf16_kernel<<<(kHidden + 255) / 256, 256, 0, stream>>>(d_t_h, t_mlp2_b, 1, kHidden);

        // 2. target_proj(state) -> d_audio_4d[:, 0:2048] -> proj_in + music_h -> d_hidden[audio_start:]
        gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_state_bf16, target_proj_w, d_target_emb,
                  S, kHidden, kLatentDim, true, stream);
        add_bias_bf16_kernel<<<(static_cast<size_t>(S) * kHidden + 255) / 256, 256, 0, stream>>>(
            d_target_emb, target_proj_b, S, kHidden);
        copy_target_into_4d_kernel<<<(static_cast<size_t>(S) * kHidden + 255) / 256, 256, 0, stream>>>(
            d_target_emb, d_audio_4d, S);

        // Pack [prompt_h, lyric_h, vocal_null, time_h, audio_h] into d_hidden
        HALO_HIP_CHECK(hipMemcpyAsync(d_hidden, d_prompt_h, static_cast<size_t>(P) * kHidden * sizeof(hip_bfloat16),
                                      hipMemcpyDeviceToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_hidden + static_cast<size_t>(P) * kHidden, d_lyric_h,
                                      static_cast<size_t>(L) * kHidden * sizeof(hip_bfloat16),
                                      hipMemcpyDeviceToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_hidden + static_cast<size_t>(P + L) * kHidden, vocal_null,
                                      kHidden * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        HALO_HIP_CHECK(hipMemcpyAsync(d_hidden + static_cast<size_t>(P + L + 1) * kHidden, d_t_h,
                                      kHidden * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream));

        hip_bfloat16* audio_dst = d_hidden + static_cast<size_t>(audio_start) * kHidden;
        gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_audio_4d, proj_in_w, audio_dst,
                  S, kHidden, 8192, true, stream);
        add_bias_bf16_kernel<<<(static_cast<size_t>(S) * kHidden + 255) / 256, 256, 0, stream>>>(
            audio_dst, proj_in_b, S, kHidden);
        add_inplace_bf16_kernel<<<(static_cast<size_t>(S) * kHidden + 255) / 256, 256, 0, stream>>>(
            audio_dst, d_music_h, static_cast<size_t>(S) * kHidden);

        // 3. 24-layer Bidirectional Transformer
        for (int li = 0; li < kNumLayers; ++li) {
            const DitLayerWeights& lw = layers[li];
            rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(d_hidden, lw.in_norm, d_norm, N, kHidden);

            if (lw.is_full_attn) {
                gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_norm, lw.qkv_proj, d_proj_big,
                          N, 5120, kHidden, true, stream);
                full_attn_prep_kernel<<<dim3(N, kQHeads + kKvHeads), 256, 0, stream>>>(
                    d_proj_big, lw.q_norm, lw.k_norm, d_q_bf16, d_gate_bf16, d_k_bf16, d_v_bf16, N);
                bidir_gqa_flash_attn_kernel<<<dim3((N + 3) / 4, kQHeads), 128, 0, stream>>>(
                    d_q_bf16, d_gate_bf16, d_k_bf16, d_v_bf16, d_attn_out, N);
                gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_attn_out, lw.o_proj, d_mixed,
                          N, kHidden, kHidden, true, stream);
                if (lw.has_refiner) {
                    refiner_cross_attn_kernel<hip_bfloat16><<<dim3(S, kQHeads), kHeadDim, 0, stream>>>(
                        d_q_bf16 + static_cast<size_t>(audio_start) * kHidden,
                        lw.refiner_key, lw.refiner_val, lw.refiner_scale,
                        d_mixed + static_cast<size_t>(audio_start) * kHidden, S, kQHeads, kHeadDim);
                }
            } else {
                const bool rev = (li & 1) != 0;
                const hip_bfloat16* gdn_in = d_norm;
                if (rev) {
                    const size_t tot8 = static_cast<size_t>(N) * (kHidden >> 3);
                    reverse_rows_bf16_kernel<<<(tot8 + 255) / 256, 256, 0, stream>>>(d_norm, d_rev, N, kHidden);
                    gdn_in = d_rev;
                }
                gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, gdn_in, lw.in_proj_qkvzba, d_proj_big,
                          N, 8224, kHidden, true, stream);
                const size_t conv_tot = static_cast<size_t>(N) * 6144;
                gdn_prep_conv1d_kernel<<<(conv_tot + 255) / 256, 256, 0, stream>>>(
                    d_proj_big, lw.conv1d_w, lw.a_log, lw.dt_bias,
                    d_q_raw, d_k_raw, d_v_raw, d_z_bf16, d_decay, d_beta, N);
                gdn_l2norm_qk_kernel<<<dim3(N, kGdnHeads), kGdnDim, 0, stream>>>(
                    d_q_raw, d_k_raw, d_q_norm, d_k_norm, N);
                gdn_scan_lds32k_kernel<<<kGdnHeads * 4, 32, 0, stream>>>(
                    d_q_norm, d_k_norm, d_v_raw, d_decay, d_beta, d_gdn_y, N);
                gdn_rmsnorm_gated_kernel<<<dim3(N, kGdnHeads), kGdnDim, 0, stream>>>(
                    d_gdn_y, d_z_bf16, lw.gdn_norm, d_attn_out, N);

                if (rev) {
                    gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_attn_out, lw.out_proj, d_rev,
                              N, kHidden, kHidden, true, stream);
                    const size_t tot8 = static_cast<size_t>(N) * (kHidden >> 3);
                    reverse_rows_bf16_kernel<<<(tot8 + 255) / 256, 256, 0, stream>>>(d_rev, d_mixed, N, kHidden);
                    if (lw.has_refiner) {
                        const size_t qtot = static_cast<size_t>(N) * kHidden;
                        reverse_rows_f32_kernel<<<(qtot + 255) / 256, 256, 0, stream>>>(d_q_raw, d_q_rev, N, kHidden);
                        refiner_cross_attn_kernel<float><<<dim3(S, kGdnHeads), kGdnDim, 0, stream>>>(
                            d_q_rev + static_cast<size_t>(audio_start) * kHidden,
                            lw.refiner_key, lw.refiner_val, lw.refiner_scale,
                            d_mixed + static_cast<size_t>(audio_start) * kHidden, S, kGdnHeads, kGdnDim);
                    }
                } else {
                    gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_attn_out, lw.out_proj, d_mixed,
                              N, kHidden, kHidden, true, stream);
                    if (lw.has_refiner) {
                        refiner_cross_attn_kernel<float><<<dim3(S, kGdnHeads), kGdnDim, 0, stream>>>(
                            d_q_raw + static_cast<size_t>(audio_start) * kHidden,
                            lw.refiner_key, lw.refiner_val, lw.refiner_scale,
                            d_mixed + static_cast<size_t>(audio_start) * kHidden, S, kGdnHeads, kGdnDim);
                    }
                }
            }

            // First residual + post-norm + SwiGLU MLP + second residual
            add_inplace_bf16_kernel<<<(static_cast<size_t>(N) * kHidden + 255) / 256, 256, 0, stream>>>(
                d_hidden, d_mixed, static_cast<size_t>(N) * kHidden);
            rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(d_hidden, lw.post_norm, d_norm, N, kHidden);
            gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_norm, lw.gate_up_proj, d_proj_big,
                      N, 2 * kInter, kHidden, true, stream);
            swiglu_rows_bf16_kernel<<<(static_cast<size_t>(N) * kInter + 255) / 256, 256, 0, stream>>>(
                d_proj_big, d_mlp_mid, N, kInter);
            gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_mlp_mid, lw.down_proj, d_mixed,
                      N, kHidden, kInter, true, stream);
            add_inplace_bf16_kernel<<<(static_cast<size_t>(N) * kHidden + 255) / 256, 256, 0, stream>>>(
                d_hidden, d_mixed, static_cast<size_t>(N) * kHidden);
        }

        // 4. Final norm on audio rows + depatch (proj_out is ConvTranspose1d -> nt=false!) + flow_head
        rmsnorm_bf16_kernel<<<S, 256, 0, stream>>>(
            d_hidden + static_cast<size_t>(audio_start) * kHidden, final_norm, d_norm, S, kHidden);
        // PyTorch: F.linear(audio_out, self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        //        = audio_out @ (W^T)^T + b = audio_out @ W + b -> nt = false!
        gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_norm, proj_out_w, d_mixed,
                  S, kHidden, kHidden, false, stream);
        add_bias_bf16_kernel<<<(static_cast<size_t>(S) * kHidden + 255) / 256, 256, 0, stream>>>(
            d_mixed, proj_out_b, S, kHidden);
        gemm_bf16(blas, gemm_cache, blas_ws, blas_ws_sz, d_mixed, flow_head_w, d_vel_bf16,
                  S, kLatentDim, kHidden, true, stream);
        add_bias_bf16_kernel<<<(static_cast<size_t>(S) * kLatentDim + 255) / 256, 256, 0, stream>>>(
            d_vel_bf16, flow_head_b, S, kLatentDim);
        bf16_to_f32_kernel<<<(static_cast<size_t>(S) * kLatentDim + 255) / 256, 256, 0, stream>>>(
            d_vel_bf16, vel_out, static_cast<size_t>(S) * kLatentDim);
    }
};

extern "C" {

HaloDitEngine* halo_dit_create(const char* safetensors_path) {
    if (!safetensors_path) return nullptr;
    HaloStFile st;
    if (!st.open_file(safetensors_path)) return nullptr;

    auto* e = new HaloDitEngine();
    HALO_HIP_CHECK(hipStreamCreate(&e->stream));
    if (hipblasLtCreate(&e->blas) != HIPBLAS_STATUS_SUCCESS) {
        halo_dit_destroy(e);
        return nullptr;
    }
    HALO_HIP_CHECK(hipMalloc(&e->blas_ws, e->blas_ws_sz));

    e->target_proj_w = upload_dit<hip_bfloat16>(st, "model.target_proj.weight");
    e->target_proj_b = upload_dit<hip_bfloat16>(st, "model.target_proj.bias");
    e->src_proj_w = upload_dit<hip_bfloat16>(st, "model.src_proj.weight");
    e->src_proj_b = upload_dit<hip_bfloat16>(st, "model.src_proj.bias");
    e->proj_in_w = upload_dit<hip_bfloat16>(st, "model.proj_in.weight");
    e->proj_in_b = upload_dit<hip_bfloat16>(st, "model.proj_in.bias");
    e->proj_out_w = upload_dit<hip_bfloat16>(st, "model.proj_out.weight");
    e->proj_out_b = upload_dit<hip_bfloat16>(st, "model.proj_out.bias");
    e->prompt_proj_w = upload_dit<hip_bfloat16>(st, "model.prompt_proj.weight");
    e->prompt_proj_b = upload_dit<hip_bfloat16>(st, "model.prompt_proj.bias");
    e->lyric_proj_w = upload_dit<hip_bfloat16>(st, "model.lyric_proj.weight");
    e->lyric_proj_b = upload_dit<hip_bfloat16>(st, "model.lyric_proj.bias");
    e->flow_head_w = upload_dit<hip_bfloat16>(st, "model.flow_head.weight");
    e->flow_head_b = upload_dit<hip_bfloat16>(st, "model.flow_head.bias");
    e->t_mlp0_w = upload_dit<hip_bfloat16>(st, "model.t_embed.mlp.0.weight");
    e->t_mlp0_b = upload_dit<hip_bfloat16>(st, "model.t_embed.mlp.0.bias");
    e->t_mlp2_w = upload_dit<hip_bfloat16>(st, "model.t_embed.mlp.2.weight");
    e->t_mlp2_b = upload_dit<hip_bfloat16>(st, "model.t_embed.mlp.2.bias");
    e->mask_embed = upload_dit<hip_bfloat16>(st, "model.embeddings.mask_embed.weight");
    e->time_embed = upload_dit<hip_bfloat16>(st, "model.embeddings.time_embed.weight");
    e->music_embed = upload_dit<hip_bfloat16>(st, "model.embeddings.ace_music_token_embed.weight");
    e->music_proj_w = upload_dit<hip_bfloat16>(st, "model.embeddings.ace_music_token_proj.weight");
    e->vocal_null = upload_dit<hip_bfloat16>(st, "model.vocal_ref_encoder.null_token");
    e->final_norm = upload_dit<hip_bfloat16>(st, "model.final_norm.weight");
    e->silence_latents = upload_dit<float>(st, "silence_latents");

    bool ok = e->target_proj_w && e->target_proj_b && e->src_proj_w && e->src_proj_b &&
              e->proj_in_w && e->proj_in_b && e->proj_out_w && e->proj_out_b &&
              e->prompt_proj_w && e->prompt_proj_b && e->lyric_proj_w && e->lyric_proj_b &&
              e->flow_head_w && e->flow_head_b && e->t_mlp0_w && e->t_mlp0_b &&
              e->t_mlp2_w && e->t_mlp2_b && e->mask_embed && e->time_embed &&
              e->music_embed && e->music_proj_w && e->vocal_null && e->final_norm && e->silence_latents;

    for (int i = 0; i < kNumLayers && ok; ++i) {
        DitLayerWeights& lw = e->layers[i];
        lw.is_full_attn = ((i + 1) % 4 == 0);
        lw.has_refiner = (i >= 18);
        const std::string pfx = "model.transformer.layers." + std::to_string(i) + ".";
        lw.in_norm = upload_dit<hip_bfloat16>(st, pfx + "input_layernorm.weight");
        lw.post_norm = upload_dit<hip_bfloat16>(st, pfx + "post_attention_layernorm.weight");
        lw.gate_up_proj = upload_dit<hip_bfloat16>(st, pfx + "mlp.gate_up_proj.weight");
        lw.down_proj = upload_dit<hip_bfloat16>(st, pfx + "mlp.down_proj.weight");
        ok = ok && lw.in_norm && lw.post_norm && lw.gate_up_proj && lw.down_proj;
        if (lw.is_full_attn) {
            lw.qkv_proj = upload_dit<hip_bfloat16>(st, pfx + "self_attn.qkv_proj.weight");
            lw.o_proj = upload_dit<hip_bfloat16>(st, pfx + "self_attn.o_proj.weight");
            lw.q_norm = upload_dit<hip_bfloat16>(st, pfx + "self_attn.q_norm.weight");
            lw.k_norm = upload_dit<hip_bfloat16>(st, pfx + "self_attn.k_norm.weight");
            ok = ok && lw.qkv_proj && lw.o_proj && lw.q_norm && lw.k_norm;
        } else {
            lw.in_proj_qkvzba = upload_dit<hip_bfloat16>(st, pfx + "linear_attn.in_proj_qkvzba.weight");
            lw.out_proj = upload_dit<hip_bfloat16>(st, pfx + "linear_attn.out_proj.weight");
            lw.conv1d_w = upload_dit<hip_bfloat16>(st, pfx + "linear_attn.conv1d.weight");
            lw.a_log = upload_dit<float>(st, pfx + "linear_attn.A_log");
            lw.dt_bias = upload_dit<float>(st, pfx + "linear_attn.dt_bias");
            lw.gdn_norm = upload_dit<hip_bfloat16>(st, pfx + "linear_attn.norm.weight");
            ok = ok && lw.in_proj_qkvzba && lw.out_proj && lw.conv1d_w && lw.a_log && lw.dt_bias && lw.gdn_norm;
        }
        if (lw.has_refiner) {
            lw.refiner_key = upload_dit<hip_bfloat16>(st, pfx + "refiner_key");
            lw.refiner_val = upload_dit<hip_bfloat16>(st, pfx + "refiner_value");
            const HaloStTensorMeta* ms = st.find(pfx + "refiner_scale");
            if (!ms || (ms->off1 - ms->off0) != sizeof(float)) ok = false;
            else std::memcpy(&lw.refiner_scale, st.data_base + ms->off0, sizeof(float));
            ok = ok && lw.refiner_key && lw.refiner_val;
        }
    }

    if (!ok) {
        halo_dit_destroy(e);
        return nullptr;
    }
    return e;
}

void halo_dit_destroy(HaloDitEngine* e) {
    if (!e) return;
    e->free_scratch();
    for (auto& kv : e->gemm_cache) {
        hipblasLtMatrixLayoutDestroy(kv.second.layoutB);
        hipblasLtMatrixLayoutDestroy(kv.second.layoutA);
        hipblasLtMatrixLayoutDestroy(kv.second.layoutC);
        hipblasLtMatmulDescDestroy(kv.second.desc);
    }
    e->gemm_cache.clear();
    auto cf = [](auto*& p) { if (p) { hipFree(p); p = nullptr; } };
    cf(e->target_proj_w); cf(e->target_proj_b); cf(e->src_proj_w); cf(e->src_proj_b);
    cf(e->proj_in_w); cf(e->proj_in_b); cf(e->proj_out_w); cf(e->proj_out_b);
    cf(e->prompt_proj_w); cf(e->prompt_proj_b); cf(e->lyric_proj_w); cf(e->lyric_proj_b);
    cf(e->flow_head_w); cf(e->flow_head_b); cf(e->t_mlp0_w); cf(e->t_mlp0_b);
    cf(e->t_mlp2_w); cf(e->t_mlp2_b); cf(e->mask_embed); cf(e->time_embed);
    cf(e->music_embed); cf(e->music_proj_w); cf(e->vocal_null); cf(e->final_norm);
    cf(e->silence_latents);
    for (int i = 0; i < kNumLayers; ++i) {
        auto& lw = e->layers[i];
        cf(lw.in_norm); cf(lw.post_norm); cf(lw.in_proj_qkvzba); cf(lw.out_proj);
        cf(lw.conv1d_w); cf(lw.a_log); cf(lw.dt_bias); cf(lw.gdn_norm);
        cf(lw.qkv_proj); cf(lw.o_proj); cf(lw.q_norm); cf(lw.k_norm);
        cf(lw.refiner_key); cf(lw.refiner_val); cf(lw.gate_up_proj); cf(lw.down_proj);
    }
    if (e->blas_ws) hipFree(e->blas_ws);
    if (e->blas) hipblasLtDestroy(e->blas);
    if (e->stream) hipStreamDestroy(e->stream);
    delete e;
}

int halo_dit_generate_window(HaloDitEngine* e, const HaloDitInput* in, float* latent) {
    if (!e || !in || !latent || !in->prompt_emb || !in->lyric_emb || !in->music_tokens || !in->noise) return -1;
    const int P = static_cast<int>(in->prompt_tokens);
    const int L = static_cast<int>(in->lyric_tokens);
    const int S = static_cast<int>(in->frames);
    const int N = P + L + 2 + S;
    e->ensure_scratch(N, S);

    // 1. Precompute constant prompt_h [P, 2048] and lyric_h [L, 2048]
    float* d_tmp_f32 = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_tmp_f32, static_cast<size_t>(std::max(P, L)) * kTextDim * sizeof(float)));
    // Prompt
    HALO_HIP_CHECK(hipMemcpyAsync(d_tmp_f32, in->prompt_emb, static_cast<size_t>(P) * kTextDim * sizeof(float),
                                  hipMemcpyHostToDevice, e->stream));
    f32_to_bf16_kernel<<<(static_cast<size_t>(P) * kTextDim + 255) / 256, 256, 0, e->stream>>>(
        d_tmp_f32, e->d_norm, static_cast<size_t>(P) * kTextDim);
    gemm_bf16(e->blas, e->gemm_cache, e->blas_ws, e->blas_ws_sz, e->d_norm, e->prompt_proj_w, e->d_prompt_h,
              P, kHidden, kTextDim, true, e->stream);
    add_bias_bf16_kernel<<<(static_cast<size_t>(P) * kHidden + 255) / 256, 256, 0, e->stream>>>(
        e->d_prompt_h, e->prompt_proj_b, P, kHidden);
    // Lyric
    HALO_HIP_CHECK(hipMemcpyAsync(d_tmp_f32, in->lyric_emb, static_cast<size_t>(L) * kTextDim * sizeof(float),
                                  hipMemcpyHostToDevice, e->stream));
    f32_to_bf16_kernel<<<(static_cast<size_t>(L) * kTextDim + 255) / 256, 256, 0, e->stream>>>(
        d_tmp_f32, e->d_norm, static_cast<size_t>(L) * kTextDim);
    gemm_bf16(e->blas, e->gemm_cache, e->blas_ws, e->blas_ws_sz, e->d_norm, e->lyric_proj_w, e->d_lyric_h,
              L, kHidden, kTextDim, true, e->stream);
    add_bias_bf16_kernel<<<(static_cast<size_t>(L) * kHidden + 255) / 256, 256, 0, e->stream>>>(
        e->d_lyric_h, e->lyric_proj_b, L, kHidden);
    HALO_HIP_CHECK(hipFree(d_tmp_f32));

    // 2. Precompute constant src_emb, mask_emb, time_emb into d_audio_4d[:, 2048:8192]
    f32_to_bf16_kernel<<<(static_cast<size_t>(S) * kLatentDim + 255) / 256, 256, 0, e->stream>>>(
        e->silence_latents, e->d_state_bf16, static_cast<size_t>(S) * kLatentDim);
    gemm_bf16(e->blas, e->gemm_cache, e->blas_ws, e->blas_ws_sz, e->d_state_bf16, e->src_proj_w, e->d_target_emb,
              S, kHidden, kLatentDim, true, e->stream);
    add_bias_bf16_kernel<<<(static_cast<size_t>(S) * kHidden + 255) / 256, 256, 0, e->stream>>>(
        e->d_target_emb, e->src_proj_b, S, kHidden);
    build_audio_const_kernel<<<(static_cast<size_t>(S) * kHidden + 255) / 256, 256, 0, e->stream>>>(
        e->d_target_emb, e->mask_embed, e->time_embed, e->d_audio_4d, S);

    // 3. Precompute constant music_h [S, 2048]
    int64_t* d_codes = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_codes, static_cast<size_t>(S) * sizeof(int64_t)));
    HALO_HIP_CHECK(hipMemcpyAsync(d_codes, in->music_tokens, static_cast<size_t>(S) * sizeof(int64_t),
                                  hipMemcpyHostToDevice, e->stream));
    lookup_music_embed_kernel<<<(static_cast<size_t>(S) * kMusicDim + 255) / 256, 256, 0, e->stream>>>(
        e->music_embed, d_codes, e->d_music_e, S);
    gemm_bf16(e->blas, e->gemm_cache, e->blas_ws, e->blas_ws_sz, e->d_music_e, e->music_proj_w, e->d_music_h,
              S, kHidden, kMusicDim, true, e->stream);
    HALO_HIP_CHECK(hipFree(d_codes));

    // 4. AB3 Flow Solver (steps=15 -> 16 NFE HP, steps=8 -> 9 NFE Max-Speed, shift=1.0)
    const size_t lat_elems = static_cast<size_t>(S) * kLatentDim;
    HALO_HIP_CHECK(hipMemsetAsync(e->d_x0, 0, lat_elems * sizeof(float), e->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_eps, in->noise, lat_elems * sizeof(float), hipMemcpyHostToDevice, e->stream));

    const int n_intervals = (in->steps >= 2 && in->steps <= 100) ? in->steps : 15;
    std::vector<float> times(static_cast<size_t>(n_intervals + 1));
    for (int i = 0; i <= n_intervals; ++i) {
        times[i] = 1.0f - static_cast<float>(i) / static_cast<float>(n_intervals);
    }

    std::vector<float> hist_nodes;
    int hist_ring[3] = {0, 1, 2};
    int hist_count = 0;

    for (int idx = 0; idx < n_intervals; ++idx) {
        const float t = times[idx];
        const float step = t - times[idx + 1];

        // Evaluate velocity at (x0, eps, t) -> d_hist[slot]
        blend_state_kernel<<<(lat_elems + 255) / 256, 256, 0, e->stream>>>(
            e->d_x0, e->d_eps, t, e->d_state_bf16, e->d_state_f32, lat_elems);

        // Rotate history ring: newest goes into slot hist_ring[2], then shift [2, 0, 1]
        const int new_slot = hist_ring[2];
        hist_ring[2] = hist_ring[1];
        hist_ring[1] = hist_ring[0];
        hist_ring[0] = new_slot;
        e->forward_nfe(t, P, L, S, e->d_hist[new_slot]);

        hist_nodes.insert(hist_nodes.begin(), t);
        if (hist_nodes.size() > 3) hist_nodes.resize(3);
        if (hist_count < 3) ++hist_count;

        if (idx == 0) {
            // Midpoint start: evaluate at (state - t*v, state + (1-t)*v, t - step/2)
            ode_update_kernel<<<(lat_elems + 255) / 256, 256, 0, e->stream>>>(
                e->d_state_f32, e->d_hist[hist_ring[0]], t, e->d_x0, e->d_eps, lat_elems);
            blend_state_kernel<<<(lat_elems + 255) / 256, 256, 0, e->stream>>>(
                e->d_x0, e->d_eps, t - 0.5f * step, e->d_state_bf16, nullptr, lat_elems);
            e->forward_nfe(t - 0.5f * step, P, L, S, e->d_inc_f32);
        } else {
            const auto w = ab_weights(hist_nodes, t, t - step);
            const float* h0 = e->d_hist[hist_ring[0]];
            const float* h1 = (hist_count >= 2) ? e->d_hist[hist_ring[1]] : nullptr;
            const float* h2 = (hist_count >= 3) ? e->d_hist[hist_ring[2]] : nullptr;
            const float w0 = w[0];
            const float w1 = (w.size() >= 2) ? w[1] : 0.0f;
            const float w2 = (w.size() >= 3) ? w[2] : 0.0f;
            ab_combine_kernel<<<(lat_elems + 255) / 256, 256, 0, e->stream>>>(
                h0, h1, h2, w0, w1, w2, e->d_inc_f32, lat_elems);
        }
        ode_update_kernel<<<(lat_elems + 255) / 256, 256, 0, e->stream>>>(
            e->d_state_f32, e->d_inc_f32, t, e->d_x0, e->d_eps, lat_elems);
    }

    HALO_HIP_CHECK(hipMemcpyAsync(latent, e->d_x0, lat_elems * sizeof(float), hipMemcpyDeviceToHost, e->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(e->stream));
    return 0;
}

}  // extern "C"
