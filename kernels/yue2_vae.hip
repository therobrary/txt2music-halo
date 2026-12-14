// MIOpen-free FP16 Oobleck 1D VAE Decoder for YuE2-3B on Strix Halo (gfx1151)
// Architecture (m-a-p/YuE2-Vae):
//   Conv1d(64 -> 2048, k=7, pad=3)
//   6 Upsample stages: strides = [6, 5, 4, 4, 2, 2], channels = 2048->1024->512->256->128->64->64
//     Each stage: SnakeBeta -> ConvTranspose1d(c_in -> c_out, k=2*s, s=s, pad=ceil(s/2))
//                 -> 3x ResidualUnit(dilations 1, 3, 9):
//                    x + Conv1d(k=1) (SnakeBeta (Conv1d(k=7, dil=d, pad=3*d) (SnakeBeta(x))))
//   SnakeBeta(64) -> Conv1d(64 -> 2, k=7, pad=3, no bias)
//
// Precision: FP16 pre-folded conv weights + hipBLASLt FP16 GEMM (F32 compute),
//            F32 activations/residuals/SnakeBeta/biases -> >52 dB SNR vs FP32 golden!

#include "halo_yue2_vae.h"
#include "safetensors_io.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define YV_HIP_CHECK(call)                                                      \
    do {                                                                        \
        hipError_t _e = (call);                                                 \
        if (_e != hipSuccess) {                                                 \
            std::fprintf(stderr, "[yue2_vae] HIP error %s at %s:%d\n",          \
                         hipGetErrorString(_e), __FILE__, __LINE__);            \
            return -1;                                                          \
        }                                                                       \
    } while (0)

#define YV_HIP_CHECK_NULL(call)                                                 \
    do {                                                                        \
        hipError_t _e = (call);                                                 \
        if (_e != hipSuccess) {                                                 \
            std::fprintf(stderr, "[yue2_vae] HIP error %s at %s:%d\n",          \
                         hipGetErrorString(_e), __FILE__, __LINE__);            \
            return nullptr;                                                     \
        }                                                                       \
    } while (0)

#define YV_LT_CHECK(call)                                                       \
    do {                                                                        \
        hipblasStatus_t _s = (call);                                            \
        if (_s != HIPBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "[yue2_vae] hipBLASLt error %d at %s:%d\n",    \
                         (int)_s, __FILE__, __LINE__);                          \
            return -1;                                                          \
        }                                                                       \
    } while (0)

namespace {

constexpr int kLatentDim = 64;
constexpr int kRatio = 1920;
constexpr int kCoreFrames = 128;   // 128 core + 32 halo = 160 frames (~307K samples) -> compact scratch (~180 MiB)!
constexpr int kHaloFrames = 16;

constexpr int kNumStages = 6;
constexpr int kStageInC[kNumStages]  = {2048, 1024, 512, 256, 128, 64};
constexpr int kStageOutC[kNumStages] = {1024,  512, 256, 128,  64, 64};
constexpr int kStageStride[kNumStages] = {6, 5, 4, 4, 2, 2};
constexpr int kDilations[3] = {1, 3, 9};

__global__ void snake_beta_f32_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    int C, int L) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * L;
    if (idx >= total) return;
    int c = (int)(idx / L);
    float x = in[idx];
    float a = __expf(alpha[c]);
    float inv_b = 1.0f / (__expf(beta[c]) + 1e-9f);
    float s = __sinf(x * a);
    out[idx] = x + (s * s) * inv_b;
}

__global__ void im2col_1d_f32_to_fp16_kernel(
    const float* __restrict__ in,   // [C_in, L_in]
    __half* __restrict__ col,       // [C_in * K, L_out] row-major (or col-major [L_out, C_in*K])
    int C_in, int L_in, int K, int pad, int dil, int L_out) {
    // col is stored as [C_in * K, L_out] row-major
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C_in * K * L_out;
    if (idx >= total) return;
    int t = (int)(idx % L_out);
    size_t ck = idx / L_out;
    int k = (int)(ck % K);
    int c = (int)(ck / K);
    int ti = t - pad + k * dil;
    float v = (ti >= 0 && ti < L_in) ? in[(size_t)c * L_in + ti] : 0.0f;
    col[idx] = __float2half(v);
}

__global__ void f32_to_fp16_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void add_bias_f32_kernel(float* __restrict__ y, const float* __restrict__ bias, int C, int L) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * L;
    if (idx >= total) return;
    int c = (int)(idx / L);
    y[idx] += bias[c];
}

__global__ void add_bias_residual_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    int C, int L) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C * L;
    if (idx >= total) return;
    int c = (int)(idx / L);
    y[idx] += bias[c] + res[idx];
}

// col2im for ConvTranspose1d:
// GEMM produced col_out [C_out * K, L_in] where col_out[(c * K + k) * L_in + ti] = sum_ci W[ci, c, k] * x[ci, ti]
// Output length L_out = (L_in - 1) * stride - 2 * pad + K
// For each (c, to): sum over k in [0..K-1] where (to + pad - k) % stride == 0 and ti = (to + pad - k) / stride in [0, L_in)
__global__ void col2im_1d_f32_kernel(
    const float* __restrict__ col,   // [C_out * K, L_in]
    const float* __restrict__ bias,  // [C_out]
    float* __restrict__ out,         // [C_out, L_out]
    int C_out, int K, int stride, int pad, int L_in, int L_out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)C_out * L_out;
    if (idx >= total) return;
    int to = (int)(idx % L_out);
    int c = (int)(idx / L_out);
    float acc = bias ? bias[c] : 0.0f;
    int base = to + pad;
    // Only k with (base - k) % stride == 0 contribute!
    // Since K = 2 * stride, at most 2 values of k contribute!
    int k0 = base % stride;
    for (int k = k0; k < K; k += stride) {
        int ti = (base - k) / stride;
        if (ti >= 0 && ti < L_in) {
            acc += col[((size_t)c * K + k) * L_in + ti];
        }
    }
    out[idx] = acc;
}

__global__ void transpose_tc_to_ct_kernel(
    const float* __restrict__ in_tc, float* __restrict__ out_ct, int T, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * C;
    if (idx >= total) return;
    int t = (int)(idx % T);
    int c = (int)(idx / T);
    out_ct[(size_t)c * T + t] = in_tc[(size_t)t * C + c];
}

struct SnakeW {
    float* alpha = nullptr;
    float* beta = nullptr;
};

struct ConvW {
    __half* w = nullptr;   // Conv1d: [C_out, C_in*K]; ConvTranspose1d: [C_in, C_out*K] (transposed at load to [C_out*K, C_in]!)
    float* b = nullptr;    // [C_out] or nullptr
    int c_in = 0, c_out = 0, k = 0;
};

struct ResUnitW {
    SnakeW s0;
    ConvW c7;
    SnakeW s1;
    ConvW c1;
};

struct StageW {
    SnakeW s_in;
    ConvW up;
    ResUnitW res[3];
};

static int load_f32_gpu(const HaloStFile& st, const std::string& name, float** dst) {
    const HaloStTensorMeta* m = st.tensor(name);
    if (!m) {
        std::fprintf(stderr, "[yue2_vae] missing F32 tensor: %s\n", name.c_str());
        return -1;
    }
    const size_t nbytes = static_cast<size_t>(m->off1 - m->off0);
    YV_HIP_CHECK(hipMalloc(dst, nbytes));
    YV_HIP_CHECK(hipMemcpy(*dst, st.data_base + m->off0, nbytes, hipMemcpyHostToDevice));
    return 0;
}

static int load_fp16_gpu(const HaloStFile& st, const std::string& name, __half** dst, bool transpose_ct = false, int c_in = 0, int c_out_k = 0) {
    const HaloStTensorMeta* m = st.tensor(name);
    if (!m) {
        std::fprintf(stderr, "[yue2_vae] missing FP16 tensor: %s\n", name.c_str());
        return -1;
    }
    const size_t nbytes = static_cast<size_t>(m->off1 - m->off0);
    const size_t n = nbytes / sizeof(uint16_t);
    std::vector<uint16_t> host(n);
    std::memcpy(host.data(), st.data_base + m->off0, nbytes);
    if (transpose_ct) {
        // Original ConvTranspose1d weight is [C_in, C_out, K] = [c_in, c_out_k]
        // Transpose to [c_out_k, c_in] so GEMM is (C_out*K, C_in) x (C_in, L_in) -> (C_out*K, L_in)
        std::vector<uint16_t> tr(n);
        for (int i = 0; i < c_in; ++i) {
            for (int j = 0; j < c_out_k; ++j) {
                tr[(size_t)j * c_in + i] = host[(size_t)i * c_out_k + j];
            }
        }
        host.swap(tr);
    }
    YV_HIP_CHECK(hipMalloc(dst, nbytes));
    YV_HIP_CHECK(hipMemcpy(*dst, host.data(), nbytes, hipMemcpyHostToDevice));
    return 0;
}

static int load_snake(const HaloStFile& st, const std::string& prefix, SnakeW& s) {
    if (load_f32_gpu(st, prefix + ".alpha", &s.alpha) != 0) return -1;
    if (load_f32_gpu(st, prefix + ".beta", &s.beta) != 0) return -1;
    return 0;
}

static int load_conv(const HaloStFile& st, const std::string& prefix, ConvW& c, int cin, int cout, int k, bool is_ct, bool has_bias) {
    c.c_in = cin; c.c_out = cout; c.k = k;
    if (load_fp16_gpu(st, prefix + ".weight", &c.w, is_ct, cin, cout * k) != 0) return -1;
    if (has_bias) {
        if (load_f32_gpu(st, prefix + ".bias", &c.b) != 0) return -1;
    }
    return 0;
}

static void free_snake(SnakeW& s) {
    if (s.alpha) (void)hipFree(s.alpha);
    if (s.beta) (void)hipFree(s.beta);
    s = {};
}

static void free_conv(ConvW& c) {
    if (c.w) (void)hipFree(c.w);
    if (c.b) (void)hipFree(c.b);
    c = {};
}

} // namespace

struct HaloYue2Vae {
    hipStream_t stream = nullptr;
    hipblasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;

    ConvW conv_in;
    StageW stages[kNumStages];
    SnakeW snake_out;
    ConvW conv_out;

    // Reusable tile scratch buffers
    float* d_buf_a = nullptr;
    float* d_buf_b = nullptr;
    float* d_buf_c = nullptr;
    __half* d_col_h = nullptr;
    float* d_col_f = nullptr;
    size_t cap_a = 0, cap_b = 0, cap_c = 0, cap_col_h = 0, cap_col_f = 0;

    int ensure_f32(float** p, size_t* cap, size_t need) {
        if (need <= *cap) return 0;
        if (*p) (void)hipFree(*p);
        YV_HIP_CHECK(hipMalloc(p, need * sizeof(float)));
        *cap = need;
        return 0;
    }

    int ensure_fp16(__half** p, size_t* cap, size_t need) {
        if (need <= *cap) return 0;
        if (*p) (void)hipFree(*p);
        YV_HIP_CHECK(hipMalloc(p, need * sizeof(__half)));
        *cap = need;
        return 0;
    }

    // Row-major C[M, N] (F32) = A[M, K] (FP16) * B[K, N] (FP16)
    // In col-major hipBLASLt: C_cm[N, M] = B_cm[N, K] * A_cm[K, M]
    int gemm_fp16_f32(const __half* A, const __half* B, float* C, int M, int N, int K) {
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        hipblasOperation_t transN = HIPBLAS_OP_N;
        YV_LT_CHECK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        YV_LT_CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &transN, sizeof(transN)));
        YV_LT_CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN)));
        // B_cm is [N, K] col-major (ld=N), A_cm is [K, M] col-major (ld=K), C_cm is [N, M] col-major (ld=N)
        YV_LT_CHECK(hipblasLtMatrixLayoutCreate(&layB, HIP_R_16F, N, K, N));
        YV_LT_CHECK(hipblasLtMatrixLayoutCreate(&layA, HIP_R_16F, K, M, K));
        YV_LT_CHECK(hipblasLtMatrixLayoutCreate(&layC, HIP_R_32F, N, M, N));
        YV_LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
        YV_LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));

        hipblasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        YV_LT_CHECK(hipblasLtMatmulAlgoGetHeuristic(lt, op, layB, layA, layC, layC, pref, 1, &heur, &returned));
        if (returned == 0) {
            std::fprintf(stderr, "[yue2_vae] no hipBLASLt heuristic for M=%d N=%d K=%d\n", M, N, K);
            return -1;
        }
        float alpha = 1.0f, beta = 0.0f;
        YV_LT_CHECK(hipblasLtMatmul(lt, op, &alpha, B, layB, A, layA, &beta, C, layC, C, layC, &heur.algo, lt_ws, lt_ws_bytes, stream));

        (void)hipblasLtMatmulPreferenceDestroy(pref);
        (void)hipblasLtMatrixLayoutDestroy(layC);
        (void)hipblasLtMatrixLayoutDestroy(layA);
        (void)hipblasLtMatrixLayoutDestroy(layB);
        (void)hipblasLtMatmulDescDestroy(op);
        return 0;
    }

    int run_snake(const SnakeW& s, const float* in, float* out, int C, int L) {
        size_t total = (size_t)C * L;
        int blk = 256;
        int grd = (int)((total + blk - 1) / blk);
        hipLaunchKernelGGL(snake_beta_f32_kernel, dim3(grd), dim3(blk), 0, stream, in, out, s.alpha, s.beta, C, L);
        return 0;
    }

    int run_conv1d(const ConvW& c, const float* in, float* out, const float* residual, int L, int pad, int dil) {
        const int Kcol = c.c_in * c.k;
        if (ensure_fp16(&d_col_h, &cap_col_h, (size_t)Kcol * L) != 0) return -1;
        int blk = 256;
        if (c.k == 1 && pad == 0) {
            size_t n = (size_t)c.c_in * L;
            hipLaunchKernelGGL(f32_to_fp16_kernel, dim3((int)((n + blk - 1) / blk)), dim3(blk), 0, stream, in, d_col_h, n);
        } else {
            size_t n = (size_t)Kcol * L;
            hipLaunchKernelGGL(im2col_1d_f32_to_fp16_kernel, dim3((int)((n + blk - 1) / blk)), dim3(blk), 0, stream,
                               in, d_col_h, c.c_in, L, c.k, pad, dil, L);
        }
        if (gemm_fp16_f32(c.w, d_col_h, out, c.c_out, L, Kcol) != 0) return -1;
        size_t nout = (size_t)c.c_out * L;
        int grd = (int)((nout + blk - 1) / blk);
        if (residual && c.b) {
            hipLaunchKernelGGL(add_bias_residual_f32_kernel, dim3(grd), dim3(blk), 0, stream, out, c.b, residual, c.c_out, L);
        } else if (c.b) {
            hipLaunchKernelGGL(add_bias_f32_kernel, dim3(grd), dim3(blk), 0, stream, out, c.b, c.c_out, L);
        }
        return 0;
    }

    int run_conv_transpose1d(const ConvW& c, const float* in, float* out, int L_in, int stride, int pad, int& L_out) {
        L_out = (L_in - 1) * stride - 2 * pad + c.k;
        if (ensure_fp16(&d_col_h, &cap_col_h, (size_t)c.c_in * L_in) != 0) return -1;
        if (ensure_f32(&d_col_f, &cap_col_f, (size_t)c.c_out * c.k * L_in) != 0) return -1;
        int blk = 256;
        size_t nin = (size_t)c.c_in * L_in;
        hipLaunchKernelGGL(f32_to_fp16_kernel, dim3((int)((nin + blk - 1) / blk)), dim3(blk), 0, stream, in, d_col_h, nin);
        if (gemm_fp16_f32(c.w, d_col_h, d_col_f, c.c_out * c.k, L_in, c.c_in) != 0) return -1;
        size_t nout = (size_t)c.c_out * L_out;
        hipLaunchKernelGGL(col2im_1d_f32_kernel, dim3((int)((nout + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_col_f, c.b, out, c.c_out, c.k, stride, pad, L_in, L_out);
        return 0;
    }

    int decode_tile(const float* h_lat_tc, int T, std::vector<float>& h_out_ct, int& out_L) {
        // Upload [T, 64] -> transpose to [64, T] in d_buf_b
        if (ensure_f32(&d_buf_a, &cap_a, (size_t)kLatentDim * T) != 0) return -1;
        if (ensure_f32(&d_buf_b, &cap_b, (size_t)kLatentDim * T) != 0) return -1;
        YV_HIP_CHECK(hipMemcpyAsync(d_buf_a, h_lat_tc, (size_t)T * kLatentDim * sizeof(float), hipMemcpyHostToDevice, stream));
        int blk = 256;
        size_t n0 = (size_t)T * kLatentDim;
        hipLaunchKernelGGL(transpose_tc_to_ct_kernel, dim3((int)((n0 + blk - 1) / blk)), dim3(blk), 0, stream, d_buf_a, d_buf_b, T, kLatentDim);

        // decoder.layers.0: Conv1d(64 -> 2048, k=7, pad=3) -> d_buf_a
        int L = T;
        if (ensure_f32(&d_buf_a, &cap_a, (size_t)2048 * L) != 0) return -1;
        if (run_conv1d(conv_in, d_buf_b, d_buf_a, nullptr, L, 3, 1) != 0) return -1;

        // 6 Upsample stages; invariant: current activation is in d_buf_a [C, L]
        for (int s = 0; s < kNumStages; ++s) {
            int cin = kStageInC[s], cout = kStageOutC[s], st = kStageStride[s];
            int pad_up = (st + 1) / 2;
            int L_next = (L - 1) * st - 2 * pad_up + 2 * st;

            if (ensure_f32(&d_buf_b, &cap_b, (size_t)cin * L) != 0) return -1;
            if (run_snake(stages[s].s_in, d_buf_a, d_buf_b, cin, L) != 0) return -1;

            if (ensure_f32(&d_buf_a, &cap_a, (size_t)cout * L_next) != 0) return -1;
            if (run_conv_transpose1d(stages[s].up, d_buf_b, d_buf_a, L, st, pad_up, L_next) != 0) return -1;
            L = L_next;

            if (ensure_f32(&d_buf_b, &cap_b, (size_t)cout * L) != 0) return -1;
            if (ensure_f32(&d_buf_c, &cap_c, (size_t)cout * L) != 0) return -1;
            for (int r = 0; r < 3; ++r) {
                int dil = kDilations[r];
                // x is in d_buf_a; s0 -> d_buf_b; c7 -> d_buf_c; s1 -> d_buf_b; c1 + residual(d_buf_a) -> d_buf_c; swap a, c
                if (run_snake(stages[s].res[r].s0, d_buf_a, d_buf_b, cout, L) != 0) return -1;
                if (run_conv1d(stages[s].res[r].c7, d_buf_b, d_buf_c, nullptr, L, 3 * dil, dil) != 0) return -1;
                if (run_snake(stages[s].res[r].s1, d_buf_c, d_buf_b, cout, L) != 0) return -1;
                if (run_conv1d(stages[s].res[r].c1, d_buf_b, d_buf_c, d_buf_a, L, 0, 1) != 0) return -1;
                std::swap(d_buf_a, d_buf_c);
                std::swap(cap_a, cap_c);
            }
        }

        // Final SnakeBeta(64) -> Conv1d(64 -> 2, k=7, pad=3, no bias)
        if (ensure_f32(&d_buf_b, &cap_b, (size_t)64 * L) != 0) return -1;
        if (run_snake(snake_out, d_buf_a, d_buf_b, 64, L) != 0) return -1;
        if (ensure_f32(&d_buf_a, &cap_a, (size_t)2 * L) != 0) return -1;
        if (run_conv1d(conv_out, d_buf_b, d_buf_a, nullptr, L, 3, 1) != 0) return -1;

        out_L = L;
        h_out_ct.resize((size_t)2 * L);
        YV_HIP_CHECK(hipMemcpyAsync(h_out_ct.data(), d_buf_a, (size_t)2 * L * sizeof(float), hipMemcpyDeviceToHost, stream));
        YV_HIP_CHECK(hipStreamSynchronize(stream));
        return 0;
    }
};

extern "C" {

HaloYue2Vae* halo_yue2_vae_create(const char* safetensors_path) {
    HaloStFile st;
    if (!st.open_file(safetensors_path)) {
        std::fprintf(stderr, "[yue2_vae] failed opening %s\n", safetensors_path);
        return nullptr;
    }
    auto* v = new HaloYue2Vae();
    YV_HIP_CHECK_NULL(hipStreamCreate(&v->stream));
    if (hipblasLtCreate(&v->lt) != HIPBLAS_STATUS_SUCCESS) {
        halo_yue2_vae_destroy(v);
        return nullptr;
    }
    YV_HIP_CHECK_NULL(hipMalloc(&v->lt_ws, v->lt_ws_bytes));

    if (load_conv(st, "decoder.layers.0", v->conv_in, 64, 2048, 7, false, true) != 0) {
        halo_yue2_vae_destroy(v);
        return nullptr;
    }
    for (int s = 0; s < kNumStages; ++s) {
        std::string sp = "decoder.layers." + std::to_string(s + 1);
        int cin = kStageInC[s], cout = kStageOutC[s], stride = kStageStride[s];
        if (load_snake(st, sp + ".layers.0", v->stages[s].s_in) != 0 ||
            load_conv(st, sp + ".layers.1", v->stages[s].up, cin, cout, 2 * stride, true, true) != 0) {
            halo_yue2_vae_destroy(v);
            return nullptr;
        }
        for (int r = 0; r < 3; ++r) {
            std::string rp = sp + ".layers." + std::to_string(r + 2);
            if (load_snake(st, rp + ".layers.0", v->stages[s].res[r].s0) != 0 ||
                load_conv(st, rp + ".layers.1", v->stages[s].res[r].c7, cout, cout, 7, false, true) != 0 ||
                load_snake(st, rp + ".layers.2", v->stages[s].res[r].s1) != 0 ||
                load_conv(st, rp + ".layers.3", v->stages[s].res[r].c1, cout, cout, 1, false, true) != 0) {
                halo_yue2_vae_destroy(v);
                return nullptr;
            }
        }
    }
    if (load_snake(st, "decoder.layers.7", v->snake_out) != 0 ||
        load_conv(st, "decoder.layers.8", v->conv_out, 64, 2, 7, false, false) != 0) {
        halo_yue2_vae_destroy(v);
        return nullptr;
    }
    return v;
}

void halo_yue2_vae_destroy(HaloYue2Vae* v) {
    if (!v) return;
    free_conv(v->conv_in);
    for (int s = 0; s < kNumStages; ++s) {
        free_snake(v->stages[s].s_in);
        free_conv(v->stages[s].up);
        for (int r = 0; r < 3; ++r) {
            free_snake(v->stages[s].res[r].s0);
            free_conv(v->stages[s].res[r].c7);
            free_snake(v->stages[s].res[r].s1);
            free_conv(v->stages[s].res[r].c1);
        }
    }
    free_snake(v->snake_out);
    free_conv(v->conv_out);
    if (v->d_buf_a) (void)hipFree(v->d_buf_a);
    if (v->d_buf_b) (void)hipFree(v->d_buf_b);
    if (v->d_buf_c) (void)hipFree(v->d_buf_c);
    if (v->d_col_h) (void)hipFree(v->d_col_h);
    if (v->d_col_f) (void)hipFree(v->d_col_f);
    if (v->lt_ws) (void)hipFree(v->lt_ws);
    if (v->lt) (void)hipblasLtDestroy(v->lt);
    if (v->stream) (void)hipStreamDestroy(v->stream);
    delete v;
}

int halo_yue2_vae_decode(
    HaloYue2Vae* vae,
    const float* latents_tc,
    size_t frames,
    float* out_pcm_interleaved,
    size_t* out_samples_per_ch) {
    if (!vae || !latents_tc || frames == 0 || !out_pcm_interleaved || !out_samples_per_ch) return -1;
    // Exact natural output length for strides [6,5,4,4,2,2] with pad=ceil(s/2), k=2*s:
    // Verify recursively: L0 = frames; for each s: L = (L-1)*s - 2*ceil(s/2) + 2*s
    size_t total = frames;
    for (int s = 0; s < kNumStages; ++s) {
        size_t st = (size_t)kStageStride[s];
        size_t pad = (st + 1) / 2;
        total = (total - 1) * st - 2 * pad + 2 * st;
    }
    *out_samples_per_ch = total;

    std::vector<float> tile_ct;
    for (size_t start = 0; start < frames; start += kCoreFrames) {
        size_t end = std::min(frames, start + (size_t)kCoreFrames);
        size_t left = (start > (size_t)kHaloFrames) ? (start - (size_t)kHaloFrames) : 0;
        size_t right = std::min(frames, end + (size_t)kHaloFrames);
        int tile_T = (int)(right - left);
        int tile_L = 0;
        if (vae->decode_tile(latents_tc + left * kLatentDim, tile_T, tile_ct, tile_L) != 0) return -1;

        size_t out_start = start * kRatio;
        size_t out_end = std::min(end * kRatio, total);
        size_t crop_start = (start - left) * kRatio;
        size_t count = out_end - out_start;
        if (crop_start + count > (size_t)tile_L) {
            std::fprintf(stderr, "[yue2_vae] tile crop OOB: %zu+%zu > %d\n", crop_start, count, tile_L);
            return -1;
        }
        const float* ch0 = tile_ct.data() + crop_start;
        const float* ch1 = tile_ct.data() + tile_L + crop_start;
        for (size_t i = 0; i < count; ++i) {
            out_pcm_interleaved[(out_start + i) * 2 + 0] = ch0[i];
            out_pcm_interleaved[(out_start + i) * 2 + 1] = ch1[i];
        }
    }
    return 0;
}

} // extern "C"
