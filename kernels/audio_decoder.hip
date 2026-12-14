// MIOpen-free FP16 EAR_VAE2 SpecDecoder + self-contained FP32 4096-pt GPU iSTFT
// Target: AMD Strix Halo (gfx1151, RDNA 3.5, ROCm 10.2.0 / HIP 7.17)
//
// Design:
// - All 2D convolutions use NHWC layout [T, F, C] with tiled im2col / col2im + hipBLASLt
//   (FP16 inputs/outputs, FP32 accumulate). Zero MIOpen dependency and < 200 MiB scratch!
// - Fused SnakeBeta1d / SnakeBeta2d in FP32 registers (y = x + sin(x * alpha)^2 * inv_beta).
// - Self-contained 4096-pt radix-2 Stockham IRFFT in LDS (32 KiB per block, 1 block per STFT
//   frame) + Hann window overlap-add with exact center=True normalization matching PyTorch.

#include "halo_music.h"
#include "safetensors_io.h"

#include <hip/hip_fp16.h>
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

constexpr int kLatentDim = 128;
constexpr int kWidth = 128;       // C0
constexpr int kFftSize = 4096;
constexpr int kFreqBins = 2048;   // n_fft / 2 (Nyquist bin is 0)
constexpr int kHopSize = 480;
constexpr int kSamplesPerLatent = 1920;
constexpr int kChunkFrames = 128;
constexpr int kChunkOverlap = 32;
constexpr float kPi = 3.14159265358979323846f;

void set_status(HaloStatus* status, int code, const std::string& msg) {
    if (!status) return;
    status->code = code;
    std::snprintf(status->message, sizeof(status->message), "%s", msg.c_str());
}

// ---------------------------------------------------------------------------
// Basic HIP elementwise & tensor layout kernels
// ---------------------------------------------------------------------------

__global__ void f32_to_f16_kernel(const float* __restrict__ src,
                                  __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// SnakeBeta1d on [T, C] row-major: alpha[C], inv_beta[C]
__global__ void snake1d_kernel(const __half* __restrict__ x,
                               const float* __restrict__ alpha,
                               const float* __restrict__ inv_beta,
                               __half* __restrict__ y, int T, int C) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(T) * C;
    if (i >= n) return;
    const int c = static_cast<int>(i % C);
    const float v = __half2float(x[i]);
    const float s = sinf(v * alpha[c]);
    y[i] = __float2half(v + s * s * inv_beta[c]);
}

// SnakeBeta2d on NHWC [T, F, C]: alpha[F], inv_beta[F] (shared across channels!)
// Vectorized: 8 halfs (16 bytes) per thread when C % 8 == 0!
__global__ void snake2d_vec8_kernel(const __half* __restrict__ x,
                                    const float* __restrict__ alpha,
                                    const float* __restrict__ inv_beta,
                                    __half* __restrict__ y, int T, int F, int C) {
    const int C8 = C >> 3;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n8 = static_cast<size_t>(T) * F * C8;
    if (i >= n8) return;
    const int f = static_cast<int>((i / C8) % F);
    const float a = alpha[f];
    const float ib = inv_beta[f];
    uint4 pack = reinterpret_cast<const uint4*>(x)[i];
    __half* hp = reinterpret_cast<__half*>(&pack);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = __half2float(hp[k]);
        const float s = sinf(v * a);
        hp[k] = __float2half(v + s * s * ib);
    }
    reinterpret_cast<uint4*>(y)[i] = pack;
}

// Add F32 bias[C] to [N, C] FP16 tensor in-place (optional residual add)
__global__ void add_bias_res_f16_kernel(__half* __restrict__ y,
                                        const float* __restrict__ bias,
                                        const __half* __restrict__ res,
                                        int N, int C) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * C;
    if (i >= total) return;
    const int c = static_cast<int>(i % C);
    float v = __half2float(y[i]) + bias[c];
    if (res) v += __half2float(res[i]);
    y[i] = __float2half(v);
}

// Vectorized 8-half bias + residual add when C % 8 == 0
__global__ void add_bias_res_f16_vec8_kernel(__half* __restrict__ y,
                                             const float* __restrict__ bias,
                                             const __half* __restrict__ res,
                                             int N, int C) {
    const int C8 = C >> 3;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total8 = static_cast<size_t>(N) * C8;
    if (i >= total8) return;
    const int c0 = static_cast<int>((i % C8) << 3);
    uint4 yp = reinterpret_cast<const uint4*>(y)[i];
    __half* yh = reinterpret_cast<__half*>(&yp);
    if (res) {
        uint4 rp = reinterpret_cast<const uint4*>(res)[i];
        const __half* rh = reinterpret_cast<const __half*>(&rp);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            yh[k] = __float2half(__half2float(yh[k]) + bias[c0 + k] + __half2float(rh[k]));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            yh[k] = __float2half(__half2float(yh[k]) + bias[c0 + k]);
        }
    }
    reinterpret_cast<uint4*>(y)[i] = yp;
}

// Bottleneck reshape: [T, 8192] -> NHWC [T, F=8, C=1024]
// Flat channel index in 8192 is c * 8 + f.
__global__ void bottleneck_to_nhwc_kernel(const __half* __restrict__ src,
                                          __half* __restrict__ dst, int T) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(T) * 8 * 1024;
    if (i >= total) return;
    const int c = static_cast<int>(i & 1023);
    const int tf = static_cast<int>(i >> 10);
    const int f = tf & 7;
    const int t = tf >> 3;
    dst[i] = src[static_cast<size_t>(t) * 8192 + c * 8 + f];
}

// Split stereo [T, 8, 2048] -> left [T, 8, 1024], right [T, 8, 1024]
__global__ void split_stereo_nhwc_kernel(const __half* __restrict__ src,
                                         __half* __restrict__ left,
                                         __half* __restrict__ right, int TF) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(TF) * 1024;
    if (i >= total) return;
    const int c = static_cast<int>(i & 1023);
    const int tf = static_cast<int>(i >> 10);
    left[i] = src[static_cast<size_t>(tf) * 2048 + c];
    right[i] = src[static_cast<size_t>(tf) * 2048 + 1024 + c];
}

// Nearest upsample NHWC [T_in, F_in, C] -> [T_in*st, F_in*sf, C]
__global__ void upsample_nearest_nhwc_kernel(const __half* __restrict__ src,
                                             __half* __restrict__ dst,
                                             int T_in, int F_in, int C,
                                             int st, int sf) {
    const int C8 = C >> 3;
    const int T_out = T_in * st;
    const int F_out = F_in * sf;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total8 = static_cast<size_t>(T_out) * F_out * C8;
    if (i >= total8) return;
    const int c8 = static_cast<int>(i % C8);
    const size_t tf = i / C8;
    const int fo = static_cast<int>(tf % F_out);
    const int to = static_cast<int>(tf / F_out);
    const int ti = to / st;
    const int fi = fo / sf;
    const size_t src_i = (static_cast<size_t>(ti) * F_in + fi) * C8 + c8;
    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[src_i];
}

// ---------------------------------------------------------------------------
// Tiled im2col (for Conv2d stride=1) & col2im (for ConvTranspose2d)
// ---------------------------------------------------------------------------

// Vectorized 8-half im2col (C_in % 8 == 0 for all EAR_VAE2 convs!)
__global__ void im2col_nhwc_tile_vec8_kernel(const __half* __restrict__ x,
                                             __half* __restrict__ col,
                                             int T, int F, int C_in,
                                             int t0, int T_tile,
                                             int KH, int KW, int pad_t, int pad_f) {
    const int C8 = C_in >> 3;
    const int K8 = KH * KW * C8;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total8 = static_cast<size_t>(T_tile) * F * K8;
    if (i >= total8) return;

    const int k8 = static_cast<int>(i % K8);
    const size_t row = i / K8;
    const int fo = static_cast<int>(row % F);
    const int to = t0 + static_cast<int>(row / F);

    const int c8 = k8 % C8;
    const int kw_kh = k8 / C8;
    const int kf = kw_kh % KW;
    const int kt = kw_kh / KW;

    const int ti = to + kt - pad_t;
    const int fi = fo + kf - pad_f;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (ti >= 0 && ti < T && fi >= 0 && fi < F) {
        val = reinterpret_cast<const uint4*>(x)[(static_cast<size_t>(ti) * F + fi) * C8 + c8];
    }
    reinterpret_cast<uint4*>(col)[i] = val;
}

// Reorder ConvTranspose2d weights from [C_out, KH, KW, C_in] to [KH * KW * C_out, C_in]
__global__ void reorder_tconv_weight_kernel(const __half* __restrict__ src,
                                            __half* __restrict__ dst,
                                            int C_out, int KH, int KW, int C_in) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(C_out) * KH * KW * C_in;
    if (i >= total) return;
    const int ci = static_cast<int>(i % C_in);
    const size_t r = i / C_in;
    const int kf = static_cast<int>(r % KW);
    const size_t r2 = r / KW;
    const int kt = static_cast<int>(r2 % KH);
    const int co = static_cast<int>(r2 / KH);
    const int k_out = (kt * KW + kf) * C_out + co;
    dst[static_cast<size_t>(k_out) * C_in + ci] = src[i];
}

// Vectorized 8-half gather col2im for ConvTranspose2d (C_out % 8 == 0 for all EAR_VAE2 blocks!)
__global__ void col2im_gather_tile_vec8_kernel(
    const __half* __restrict__ col,
    const float* __restrict__ bias,
    const __half* __restrict__ shortcut,
    __half* __restrict__ out,
    int T_in, int F_in, int C_out,
    int /*T_out_target*/, int F_out_target,
    int st, int sf, int KH, int KW, int pad_t, int pad_f,
    int crop_t, int crop_f,
    int ti0, int T_in_tile,
    int to0, int T_out_tile) {
    const int C8 = C_out >> 3;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total8 = static_cast<size_t>(T_out_tile) * F_out_target * C8;
    if (i >= total8) return;

    const int c8 = static_cast<int>(i % C8);
    const int c0 = c8 << 3;
    const size_t tf = i / C8;
    const int fo = static_cast<int>(tf % F_out_target);
    const int to = to0 + static_cast<int>(tf / F_out_target);

    const int to_raw = to + crop_t;
    const int fo_raw = fo + crop_f;

    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = bias[c0 + k];

    const size_t out_idx8 = (static_cast<size_t>(to) * F_out_target + fo) * C8 + c8;
    if (shortcut) {
        const uint4 sp = reinterpret_cast<const uint4*>(shortcut)[out_idx8];
        const __half* sh = reinterpret_cast<const __half*>(&sp);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += __half2float(sh[k]);
    }

    const int K_out8 = KH * KW * C8;
    const uint4* col8 = reinterpret_cast<const uint4*>(col);
    for (int kt = 0; kt < KH; ++kt) {
        const int num_t = to_raw + pad_t - kt;
        if (num_t < 0 || (num_t % st) != 0) continue;
        const int ti = num_t / st;
        if (ti < 0 || ti >= T_in) continue;
        const int ti_local = ti - ti0;
        if (ti_local < 0 || ti_local >= T_in_tile) continue;

        for (int kf = 0; kf < KW; ++kf) {
            const int num_f = fo_raw + pad_f - kf;
            if (num_f < 0 || (num_f % sf) != 0) continue;
            const int fi = num_f / sf;
            if (fi < 0 || fi >= F_in) continue;

            const size_t col_row = static_cast<size_t>(ti_local) * F_in + fi;
            const int col_c8 = (kt * KW + kf) * C8 + c8;
            const uint4 cp = col8[col_row * K_out8 + col_c8];
            const __half* ch = reinterpret_cast<const __half*>(&cp);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += __half2float(ch[k]);
        }
    }

    uint4 op;
    __half* oh = reinterpret_cast<__half*>(&op);
    #pragma unroll
    for (int k = 0; k < 8; ++k) oh[k] = __float2half(acc[k]);
    reinterpret_cast<uint4*>(out)[out_idx8] = op;
}

// ---------------------------------------------------------------------------
// Self-contained FP32 4096-point GPU IRFFT + Hann overlap-add (center=True)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(512) irfft_4096_frames_kernel(
    const __half* __restrict__ spec_nhwc,  // [T_stft, 2048, 2] (real, imag)
    const float* __restrict__ window,      // [4096] Hann window
    float* __restrict__ frames_out,        // [T_stft, 4096] windowed time-domain frames
    int T_stft) {
    const int frame = blockIdx.x;
    if (frame >= T_stft) return;

    __shared__ float buf_re[2][2048];
    __shared__ float buf_im[2][2048];

    const __half* sp = spec_nhwc + static_cast<size_t>(frame) * 2048 * 2;
    const int tid = threadIdx.x;

    // Pack conjugate-symmetric 4096-pt spectrum into 2048-pt complex Z[k]
    for (int k = tid; k < 2048; k += 512) {
        const float xr = __half2float(sp[k * 2 + 0]);
        const float xi = (k == 0) ? 0.0f : __half2float(sp[k * 2 + 1]);
        float yr = 0.0f, yi = 0.0f;
        if (k > 0) {
            const int mk = 2048 - k;
            yr = __half2float(sp[mk * 2 + 0]);
            yi = -__half2float(sp[mk * 2 + 1]);
        }
        const float even_r = 0.5f * (xr + yr);
        const float even_i = 0.5f * (xi + yi);
        const float diff_r = 0.5f * (xr - yr);
        const float diff_i = 0.5f * (xi - yi);

        const float ang = (2.0f * kPi / 4096.0f) * static_cast<float>(k);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        // i * exp(+i * ang) = -sin + i*cos
        const float tw_r = -sn;
        const float tw_i = cs;

        const float odd_r = diff_r * tw_r - diff_i * tw_i;
        const float odd_i = diff_r * tw_i + diff_i * tw_r;

        buf_re[0][k] = even_r + odd_r;
        buf_im[0][k] = even_i + odd_i;
    }
    __syncthreads();

    // 11 Stockham radix-2 IFFT stages for N = 2048
    int src_b = 0;
    for (int stage = 0; stage < 11; ++stage) {
        const int dst_b = 1 - src_b;
        const int half_m = 1 << stage;
        const int m = half_m << 1;

        for (int b = tid; b < 1024; b += 512) {
            const int j = b & (half_m - 1);
            const int k = b >> stage;
            const int i0 = k * half_m + j;
            const int i1 = i0 + 1024;

            const float ar = buf_re[src_b][i0];
            const float ai = buf_im[src_b][i0];
            const float br = buf_re[src_b][i1];
            const float bi = buf_im[src_b][i1];

            const float ang = (2.0f * kPi / static_cast<float>(m)) * static_cast<float>(j);
            float sn, cs;
            sincosf(ang, &sn, &cs);

            const float tr = br * cs - bi * sn;
            const float ti = br * sn + bi * cs;

            const int o0 = k * m + j;
            const int o1 = o0 + half_m;
            buf_re[dst_b][o0] = ar + tr;
            buf_im[dst_b][o0] = ai + ti;
            buf_re[dst_b][o1] = ar - tr;
            buf_im[dst_b][o1] = ai - ti;
        }
        __syncthreads();
        src_b = dst_b;
    }

    constexpr float kInvN = 1.0f / 2048.0f;
    float* out = frames_out + static_cast<size_t>(frame) * 4096;
    for (int n = tid; n < 2048; n += 512) {
        out[2 * n + 0] = (buf_re[src_b][n] * kInvN) * window[2 * n + 0];
        out[2 * n + 1] = (buf_im[src_b][n] * kInvN) * window[2 * n + 1];
    }
}

__global__ void overlap_add_center_kernel(
    const float* __restrict__ frames,
    const float* __restrict__ win_sq,
    float* __restrict__ pcm_interleaved,
    int channel_idx,
    int T_stft, int original_length) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= original_length) return;

    const int p = s + (kFftSize / 2);
    int f_min = (p - (kFftSize - 1) + kHopSize - 1) / kHopSize;
    if (f_min < 0) f_min = 0;
    int f_max = p / kHopSize;
    if (f_max >= T_stft) f_max = T_stft - 1;

    float num = 0.0f;
    float den = 0.0f;
    for (int f = f_min; f <= f_max; ++f) {
        const int off = p - f * kHopSize;
        num += frames[static_cast<size_t>(f) * kFftSize + off];
        den += win_sq[off];
    }
    pcm_interleaved[static_cast<size_t>(s) * 2 + channel_idx] = (den > 1e-11f) ? (num / den) : 0.0f;
}

// ---------------------------------------------------------------------------
// Cached hipBLASLt plan handles: C[M, N] = A[M, K] @ B[N, K]^T
// ---------------------------------------------------------------------------

struct GemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t layoutB = nullptr;
    hipblasLtMatrixLayout_t layoutA = nullptr;
    hipblasLtMatrixLayout_t layoutC = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};

struct DecoderBlockWeights {
    int C_in, C_out;
    int st, sf;
    int F_in;
    int tconv_kh, tconv_kw;
    int tconv_pad_t, tconv_pad_f;

    float* act_alpha = nullptr;
    float* act_inv_beta = nullptr;
    __half* conv1_w = nullptr;
    float* conv1_b = nullptr;
    __half* tconv_w = nullptr;
    float* tconv_b = nullptr;
    __half* proj_w = nullptr;
    float* proj_b = nullptr;
};

template <typename T>
T* upload_tensor(const HaloStFile& st, const std::string& name, size_t expected_elems = 0) {
    const HaloStTensorMeta* m = st.find(name);
    if (!m) {
        std::fprintf(stderr, "Missing tensor in decoder safetensors: %s\n", name.c_str());
        return nullptr;
    }
    const size_t bytes = m->off1 - m->off0;
    if (expected_elems > 0 && bytes != expected_elems * sizeof(T)) {
        std::fprintf(stderr, "Size mismatch for %s: got %zu bytes, expected %zu\n",
                     name.c_str(), bytes, expected_elems * sizeof(T));
        return nullptr;
    }
    T* d_ptr = nullptr;
    HALO_HIP_CHECK(hipMalloc(&d_ptr, bytes));
    HALO_HIP_CHECK(hipMemcpy(d_ptr, st.data_base + m->off0, bytes, hipMemcpyHostToDevice));
    return d_ptr;
}

}  // namespace

struct HaloDecoder {
    hipStream_t stream = nullptr;
    hipblasLtHandle_t blas = nullptr;
    std::unordered_map<uint64_t, GemmPlan> gemm_plans;
    void* blas_ws = nullptr;
    size_t blas_ws_sz = 32 * 1024 * 1024;

    float* bn_act_a = nullptr;
    float* bn_act_ib = nullptr;
    float* bn_act2_a = nullptr;
    float* bn_act2_ib = nullptr;
    __half* bn_conv1_w = nullptr;
    float* bn_conv1_b = nullptr;
    __half* bn_conv2_w = nullptr;
    float* bn_conv2_b = nullptr;
    __half* bn_short_w = nullptr;
    float* bn_short_b = nullptr;

    DecoderBlockWeights pre_split{};
    DecoderBlockWeights blocks[7]{};

    __half* out_conv_w = nullptr;
    float* out_conv_b = nullptr;

    float* d_win = nullptr;
    float* d_win_sq = nullptr;

    float* d_latent_f32 = nullptr;
    __half* d_buf_a = nullptr;
    __half* d_buf_b = nullptr;
    __half* d_buf_short = nullptr;
    __half* d_col = nullptr;
    __half* d_left_in = nullptr;
    __half* d_right_in = nullptr;
    __half* d_spec = nullptr;
    float* d_istft_frames = nullptr;
    float* d_pcm_chunk = nullptr;
    size_t col_elems = 96 * 1024 * 1024;  // 192 MiB

    GemmPlan& get_gemm_plan(int M, int N, int K) {
        constexpr uint64_t kDimMask = (1ULL << 21) - 1;
        if (M <= 0 || N <= 0 || K <= 0 ||
            static_cast<uint64_t>(M) > kDimMask ||
            static_cast<uint64_t>(N) > kDimMask ||
            static_cast<uint64_t>(K) > kDimMask) {
            std::fprintf(stderr, "hipBLASLt: invalid dimensions M=%d N=%d K=%d\n", M, N, K);
            std::exit(1);
        }
        const uint64_t key = (static_cast<uint64_t>(M) << 42) |
                             (static_cast<uint64_t>(N) << 21) |
                             static_cast<uint64_t>(K);
        auto found = gemm_plans.find(key);
        if (found != gemm_plans.end()) return found->second;

        GemmPlan plan;
        hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasOperation_t opT = HIPBLAS_OP_T;
        hipblasOperation_t opN = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                        &opT, sizeof(opT));
        hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                        &opN, sizeof(opN));
        hipblasLtMatrixLayoutCreate(&plan.layoutB, HIP_R_16F, K, N, K);
        hipblasLtMatrixLayoutCreate(&plan.layoutA, HIP_R_16F, K, M, K);
        hipblasLtMatrixLayoutCreate(&plan.layoutC, HIP_R_16F, N, M, N);

        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &blas_ws_sz, sizeof(blas_ws_sz));
        hipblasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        hipblasLtMatmulAlgoGetHeuristic(blas, plan.desc, plan.layoutB, plan.layoutA,
                                        plan.layoutC, plan.layoutC, pref, 1, &heur, &returned);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            std::fprintf(stderr, "hipBLASLt: no heuristic for M=%d N=%d K=%d\n", M, N, K);
            std::exit(1);
        }
        plan.algo = heur.algo;
        return gemm_plans.emplace(key, plan).first->second;
    }

    void gemm_f16_nt(const __half* A, const __half* B, __half* C,
                     int M, int N, int K) {
        GemmPlan& plan = get_gemm_plan(M, N, K);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        hipblasStatus_t st = hipblasLtMatmul(blas, plan.desc, &alpha, B, plan.layoutB,
                                             A, plan.layoutA, &beta, C, plan.layoutC,
                                             C, plan.layoutC, &plan.algo,
                                             blas_ws, blas_ws_sz, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "hipBLASLtMatmul failed (%d) for M=%d N=%d K=%d\n",
                         static_cast<int>(st), M, N, K);
            std::exit(1);
        }
    }

    void run_conv2d(const __half* x, const __half* w, const float* bias,
                    __half* y, int T, int F, int C_in, int C_out,
                    int KH, int KW, int pad_t, int pad_f) {
        const size_t row_elems = static_cast<size_t>(F) * KH * KW * C_in;
        int T_tile = static_cast<int>(col_elems / row_elems);
        if (T_tile < 1) T_tile = 1;
        if (T_tile > T) T_tile = T;

        for (int t0 = 0; t0 < T; t0 += T_tile) {
            const int cur = std::min(T_tile, T - t0);
            const size_t tot8 = static_cast<size_t>(cur) * F * KH * KW * (C_in >> 3);
            im2col_nhwc_tile_vec8_kernel<<<(tot8 + 255) / 256, 256, 0, stream>>>(
                x, d_col, T, F, C_in, t0, cur, KH, KW, pad_t, pad_f);
            __half* y_slice = y + static_cast<size_t>(t0) * F * C_out;
            gemm_f16_nt(d_col, w, y_slice, cur * F, C_out, KH * KW * C_in);
            if ((C_out & 7) == 0) {
                const size_t y_tot8 = static_cast<size_t>(cur) * F * (C_out >> 3);
                add_bias_res_f16_vec8_kernel<<<(y_tot8 + 255) / 256, 256, 0, stream>>>(
                    y_slice, bias, nullptr, cur * F, C_out);
            } else {
                const size_t y_tot = static_cast<size_t>(cur) * F * C_out;
                add_bias_res_f16_kernel<<<(y_tot + 255) / 256, 256, 0, stream>>>(
                    y_slice, bias, nullptr, cur * F, C_out);
            }
        }
    }

    void run_tconv2d_add(const __half* x, const __half* w_reordered, const float* bias,
                         const __half* shortcut, __half* y,
                         int T_in, int F_in, int C_in, int C_out,
                         int st, int sf, int KH, int KW, int pad_t, int pad_f) {
        const int T_out_target = T_in * st;
        const int F_out_target = F_in * sf;
        const int T_out_raw = (T_in - 1) * st - 2 * pad_t + KH;
        const int F_out_raw = (F_in - 1) * sf - 2 * pad_f + KW;
        const int crop_t = (T_out_raw > T_out_target) ? ((T_out_raw - T_out_target) / 2) : 0;
        const int crop_f = (F_out_raw > F_out_target) ? ((F_out_raw - F_out_target) / 2) : 0;

        const int K_out = KH * KW * C_out;
        const size_t in_row_elems = static_cast<size_t>(F_in) * K_out;
        int max_ti_tile = static_cast<int>(col_elems / in_row_elems);
        if (max_ti_tile < 4) max_ti_tile = 4;

        const int halo = (KH + st - 1) / st + 1;
        int out_t_step = std::max(1, (max_ti_tile - 2 * halo) * st);
        if (out_t_step > T_out_target) out_t_step = T_out_target;

        for (int to0 = 0; to0 < T_out_target; to0 += out_t_step) {
            const int cur_to = std::min(out_t_step, T_out_target - to0);
            const int to_raw_first = to0 + crop_t;
            const int to_raw_last = (to0 + cur_to - 1) + crop_t;

            int ti0 = (to_raw_first + pad_t - (KH - 1)) / st;
            if (ti0 < 0) ti0 = 0;
            int ti_end = (to_raw_last + pad_t) / st + 1;
            if (ti_end > T_in) ti_end = T_in;
            const int cur_ti = ti_end - ti0;

            const __half* x_slice = x + static_cast<size_t>(ti0) * F_in * C_in;
            gemm_f16_nt(x_slice, w_reordered, d_col, cur_ti * F_in, K_out, C_in);

            const size_t y_tot8 = static_cast<size_t>(cur_to) * F_out_target * (C_out >> 3);
            col2im_gather_tile_vec8_kernel<<<(y_tot8 + 255) / 256, 256, 0, stream>>>(
                d_col, bias, shortcut, y,
                T_in, F_in, C_out, T_out_target, F_out_target,
                st, sf, KH, KW, pad_t, pad_f, crop_t, crop_f,
                ti0, cur_ti, to0, cur_to);
        }
    }

    void run_block(const DecoderBlockWeights& b, const __half* x_in, __half* tmp,
                   __half* y_out, int T) {
        const int TF_in = T * b.F_in;
        if (b.st == 1 && b.sf == 1) {
            gemm_f16_nt(x_in, b.proj_w, d_buf_short, TF_in, b.C_out, b.C_in);
            const size_t n8 = static_cast<size_t>(TF_in) * (b.C_out >> 3);
            add_bias_res_f16_vec8_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
                d_buf_short, b.proj_b, nullptr, TF_in, b.C_out);
        } else {
            gemm_f16_nt(x_in, b.proj_w, tmp, TF_in, b.C_out, b.C_in);
            const size_t n8 = static_cast<size_t>(TF_in) * (b.C_out >> 3);
            add_bias_res_f16_vec8_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
                tmp, b.proj_b, nullptr, TF_in, b.C_out);
            const size_t n_out = static_cast<size_t>(T * b.st) * (b.F_in * b.sf) * b.C_out;
            const size_t n_out8 = n_out >> 3;
            upsample_nearest_nhwc_kernel<<<(n_out8 + 255) / 256, 256, 0, stream>>>(
                tmp, d_buf_short, T, b.F_in, b.C_out, b.st, b.sf);
        }

        {
            const size_t n8 = static_cast<size_t>(TF_in) * (b.C_in >> 3);
            snake2d_vec8_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
                x_in, b.act_alpha, b.act_inv_beta, tmp, T, b.F_in, b.C_in);
        }

        run_conv2d(tmp, b.conv1_w, b.conv1_b, y_out, T, b.F_in, b.C_in, b.C_out, 3, 3, 1, 1);

        {
            const size_t n8 = static_cast<size_t>(TF_in) * (b.C_out >> 3);
            snake2d_vec8_kernel<<<(n8 + 255) / 256, 256, 0, stream>>>(
                y_out, b.act_alpha, b.act_inv_beta, tmp, T, b.F_in, b.C_out);
        }

        run_tconv2d_add(tmp, b.tconv_w, b.tconv_b, d_buf_short, y_out,
                        T, b.F_in, b.C_out, b.C_out,
                        b.st, b.sf, b.tconv_kh, b.tconv_kw, b.tconv_pad_t, b.tconv_pad_f);
    }

    void decode_chunk_gpu(const float* h_latent, int T) {
        const size_t lat_elems = static_cast<size_t>(T) * kLatentDim;
        HALO_HIP_CHECK(hipMemcpyAsync(d_latent_f32, h_latent, lat_elems * sizeof(float),
                                      hipMemcpyHostToDevice, stream));
        f32_to_f16_kernel<<<(lat_elems + 255) / 256, 256, 0, stream>>>(
            d_latent_f32, d_buf_a, lat_elems);

        // 1. Bottleneck1D
        gemm_f16_nt(d_buf_a, bn_short_w, d_buf_short, T, 8192, 128);
        add_bias_res_f16_kernel<<<(static_cast<size_t>(T) * 8192 + 255) / 256, 256, 0, stream>>>(
            d_buf_short, bn_short_b, nullptr, T, 8192);
        snake1d_kernel<<<(lat_elems + 255) / 256, 256, 0, stream>>>(
            d_buf_a, bn_act_a, bn_act_ib, d_buf_b, T, 128);
        gemm_f16_nt(d_buf_b, bn_conv1_w, d_buf_a, T, 8192, 128);
        add_bias_res_f16_kernel<<<(static_cast<size_t>(T) * 8192 + 255) / 256, 256, 0, stream>>>(
            d_buf_a, bn_conv1_b, nullptr, T, 8192);
        snake1d_kernel<<<(static_cast<size_t>(T) * 8192 + 255) / 256, 256, 0, stream>>>(
            d_buf_a, bn_act2_a, bn_act2_ib, d_buf_b, T, 8192);
        gemm_f16_nt(d_buf_b, bn_conv2_w, d_buf_a, T, 8192, 8192);
        add_bias_res_f16_kernel<<<(static_cast<size_t>(T) * 8192 + 255) / 256, 256, 0, stream>>>(
            d_buf_a, bn_conv2_b, d_buf_short, T, 8192);

        // 2. Reshape [T, 8192] -> [T, 8, 1024] in d_left_in
        bottleneck_to_nhwc_kernel<<<(static_cast<size_t>(T) * 8192 + 255) / 256, 256, 0, stream>>>(
            d_buf_a, d_left_in, T);

        // 3. pre_split_block: d_left_in [T, 8, 1024] -> d_buf_a [T, 8, 2048]
        run_block(pre_split, d_left_in, d_buf_b, d_buf_a, T);

        // 4. Stereo split -> d_left_in, d_right_in
        split_stereo_nhwc_kernel<<<(static_cast<size_t>(T) * 8 * 1024 + 255) / 256, 256, 0, stream>>>(
            d_buf_a, d_left_in, d_right_in, T * 8);

        // 5. Sequential L/R stereo branches
        const int orig_samples = T * kSamplesPerLatent;
        const int T_stft = T * 4;
        for (int ch = 0; ch < 2; ++ch) {
            const __half* src = (ch == 0) ? d_left_in : d_right_in;
            HALO_HIP_CHECK(hipMemcpyAsync(d_buf_a, src, static_cast<size_t>(T) * 8 * 1024 * sizeof(__half),
                                          hipMemcpyDeviceToDevice, stream));
            int cur_T = T;
            for (int bi = 0; bi < 7; ++bi) {
                run_block(blocks[bi], d_buf_a, d_buf_b, d_buf_a, cur_T);
                cur_T *= blocks[bi].st;
            }
            // 6. output_conv (7x7, 128 -> 2)
            run_conv2d(d_buf_a, out_conv_w, out_conv_b, d_spec, T_stft, kFreqBins, kWidth, 2, 7, 7, 3, 3);

            // 7. FP32 4096-pt GPU IRFFT + Hann overlap-add
            irfft_4096_frames_kernel<<<T_stft, 512, 0, stream>>>(
                d_spec, d_win, d_istft_frames, T_stft);
            overlap_add_center_kernel<<<(orig_samples + 255) / 256, 256, 0, stream>>>(
                d_istft_frames, d_win_sq, d_pcm_chunk, ch, T_stft, orig_samples);
        }
    }
};

namespace {

bool load_block(const HaloStFile& st, const std::string& pfx, DecoderBlockWeights& b,
                int C_in, int C_out, int st_t, int sf_f, int F_in,
                int tkh, int tkw, int tpt, int tpf, hipStream_t stream) {
    b.C_in = C_in; b.C_out = C_out; b.st = st_t; b.sf = sf_f; b.F_in = F_in;
    b.tconv_kh = tkh; b.tconv_kw = tkw; b.tconv_pad_t = tpt; b.tconv_pad_f = tpf;

    b.act_alpha = upload_tensor<float>(st, pfx + ".act.alpha", F_in);
    b.act_inv_beta = upload_tensor<float>(st, pfx + ".act.inverse_beta", F_in);
    b.conv1_w = upload_tensor<__half>(st, pfx + ".conv1.weight",
                                      static_cast<size_t>(C_out) * 3 * 3 * C_in);
    b.conv1_b = upload_tensor<float>(st, pfx + ".conv1.bias", C_out);
    b.proj_w = upload_tensor<__half>(st, pfx + ".projection.weight",
                                     static_cast<size_t>(C_out) * C_in);
    b.proj_b = upload_tensor<float>(st, pfx + ".projection.bias", C_out);
    b.tconv_b = upload_tensor<float>(st, pfx + ".transposed_conv.bias", C_out);

    const size_t t_elems = static_cast<size_t>(C_out) * tkh * tkw * C_out;
    __half* raw_tconv = upload_tensor<__half>(st, pfx + ".transposed_conv.weight", t_elems);
    if (!b.act_alpha || !b.act_inv_beta || !b.conv1_w || !b.conv1_b ||
        !b.proj_w || !b.proj_b || !b.tconv_b || !raw_tconv) {
        if (raw_tconv) hipFree(raw_tconv);
        return false;
    }
    HALO_HIP_CHECK(hipMalloc(&b.tconv_w, t_elems * sizeof(__half)));
    reorder_tconv_weight_kernel<<<(t_elems + 255) / 256, 256, 0, stream>>>(
        raw_tconv, b.tconv_w, C_out, tkh, tkw, C_out);
    HALO_HIP_CHECK(hipStreamSynchronize(stream));
    HALO_HIP_CHECK(hipFree(raw_tconv));
    return true;
}

void free_block(DecoderBlockWeights& b) {
    if (b.act_alpha) hipFree(b.act_alpha);
    if (b.act_inv_beta) hipFree(b.act_inv_beta);
    if (b.conv1_w) hipFree(b.conv1_w);
    if (b.conv1_b) hipFree(b.conv1_b);
    if (b.tconv_w) hipFree(b.tconv_w);
    if (b.tconv_b) hipFree(b.tconv_b);
    if (b.proj_w) hipFree(b.proj_w);
    if (b.proj_b) hipFree(b.proj_b);
    b = {};
}

}  // namespace

extern "C" {

HaloDecoder* halo_decoder_create(const char* safetensors_path, HaloStatus* status) {
    if (!safetensors_path) {
        set_status(status, -1, "safetensors_path is null");
        return nullptr;
    }
    HaloStFile st;
    if (!st.open_file(safetensors_path)) {
        set_status(status, -2, std::string("failed to open ") + safetensors_path);
        return nullptr;
    }

    auto* d = new HaloDecoder();
    HALO_HIP_CHECK(hipStreamCreate(&d->stream));
    if (hipblasLtCreate(&d->blas) != HIPBLAS_STATUS_SUCCESS) {
        set_status(status, -3, "hipblasLtCreate failed");
        halo_decoder_destroy(d);
        return nullptr;
    }
    HALO_HIP_CHECK(hipMalloc(&d->blas_ws, d->blas_ws_sz));

    d->bn_act_a = upload_tensor<float>(st, "bottleneck_block.act.alpha", 128);
    d->bn_act_ib = upload_tensor<float>(st, "bottleneck_block.act.inverse_beta", 128);
    d->bn_act2_a = upload_tensor<float>(st, "bottleneck_block.act2.alpha", 8192);
    d->bn_act2_ib = upload_tensor<float>(st, "bottleneck_block.act2.inverse_beta", 8192);
    d->bn_conv1_w = upload_tensor<__half>(st, "bottleneck_block.conv1.weight", 8192ULL * 128);
    d->bn_conv1_b = upload_tensor<float>(st, "bottleneck_block.conv1.bias", 8192);
    d->bn_conv2_w = upload_tensor<__half>(st, "bottleneck_block.conv2.weight", 8192ULL * 8192);
    d->bn_conv2_b = upload_tensor<float>(st, "bottleneck_block.conv2.bias", 8192);
    d->bn_short_w = upload_tensor<__half>(st, "bottleneck_block.shortcut.weight", 8192ULL * 128);
    d->bn_short_b = upload_tensor<float>(st, "bottleneck_block.shortcut.bias", 8192);

    bool ok = d->bn_act_a && d->bn_act_ib && d->bn_act2_a && d->bn_act2_ib &&
              d->bn_conv1_w && d->bn_conv1_b && d->bn_conv2_w && d->bn_conv2_b &&
              d->bn_short_w && d->bn_short_b;

    ok = ok && load_block(st, "pre_split_block", d->pre_split, 1024, 2048, 1, 1, 8, 3, 3, 1, 1, d->stream);

    struct Spec { int ci, co, st, sf, fi, tkh, tkw, tpt, tpf; };
    const Spec specs[7] = {
        {1024, 1024, 2, 2,    8, 4, 4, 1, 1},
        {1024,  512, 2, 2,   16, 4, 4, 1, 1},
        { 512,  512, 1, 2,   32, 3, 4, 1, 1},
        { 512,  512, 1, 2,   64, 3, 4, 1, 1},
        { 512,  256, 1, 4,  128, 3, 8, 1, 2},
        { 256,  256, 1, 2,  512, 3, 4, 1, 1},
        { 256,  128, 1, 2, 1024, 3, 4, 1, 1},
    };
    for (int i = 0; i < 7 && ok; ++i) {
        const auto& s = specs[i];
        ok = load_block(st, "decoder_stream." + std::to_string(i), d->blocks[i],
                        s.ci, s.co, s.st, s.sf, s.fi, s.tkh, s.tkw, s.tpt, s.tpf, d->stream);
    }

    d->out_conv_w = upload_tensor<__half>(st, "output_conv.weight", 2ULL * 7 * 7 * 128);
    d->out_conv_b = upload_tensor<float>(st, "output_conv.bias", 2);
    ok = ok && d->out_conv_w && d->out_conv_b;

    if (!ok) {
        set_status(status, -4, "failed loading one or more decoder weights");
        halo_decoder_destroy(d);
        return nullptr;
    }

    std::vector<float> h_win(kFftSize), h_win_sq(kFftSize);
    for (int n = 0; n < kFftSize; ++n) {
        const float w = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(n) / static_cast<float>(kFftSize)));
        h_win[n] = w;
        h_win_sq[n] = w * w;
    }
    HALO_HIP_CHECK(hipMalloc(&d->d_win, kFftSize * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&d->d_win_sq, kFftSize * sizeof(float)));
    HALO_HIP_CHECK(hipMemcpy(d->d_win, h_win.data(), kFftSize * sizeof(float), hipMemcpyHostToDevice));
    HALO_HIP_CHECK(hipMemcpy(d->d_win_sq, h_win_sq.data(), kFftSize * sizeof(float), hipMemcpyHostToDevice));

    const size_t max_act_elems = 512ULL * 2048 * 128;  // 256 MiB
    HALO_HIP_CHECK(hipMalloc(&d->d_latent_f32, kChunkFrames * kLatentDim * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&d->d_buf_a, max_act_elems * sizeof(__half)));
    HALO_HIP_CHECK(hipMalloc(&d->d_buf_b, max_act_elems * sizeof(__half)));
    HALO_HIP_CHECK(hipMalloc(&d->d_buf_short, max_act_elems * sizeof(__half)));
    HALO_HIP_CHECK(hipMalloc(&d->d_col, d->col_elems * sizeof(__half)));
    HALO_HIP_CHECK(hipMalloc(&d->d_left_in, kChunkFrames * 8ULL * 1024 * sizeof(__half)));
    HALO_HIP_CHECK(hipMalloc(&d->d_right_in, kChunkFrames * 8ULL * 1024 * sizeof(__half)));
    HALO_HIP_CHECK(hipMalloc(&d->d_spec, 512ULL * 2048 * 2 * sizeof(__half)));
    HALO_HIP_CHECK(hipMalloc(&d->d_istft_frames, 512ULL * kFftSize * sizeof(float)));
    HALO_HIP_CHECK(hipMalloc(&d->d_pcm_chunk, kChunkFrames * kSamplesPerLatent * 2ULL * sizeof(float)));

    set_status(status, 0, "ok");
    return d;
}

void halo_decoder_destroy(HaloDecoder* d) {
    if (!d) return;
    if (d->bn_act_a) hipFree(d->bn_act_a);
    if (d->bn_act_ib) hipFree(d->bn_act_ib);
    if (d->bn_act2_a) hipFree(d->bn_act2_a);
    if (d->bn_act2_ib) hipFree(d->bn_act2_ib);
    if (d->bn_conv1_w) hipFree(d->bn_conv1_w);
    if (d->bn_conv1_b) hipFree(d->bn_conv1_b);
    if (d->bn_conv2_w) hipFree(d->bn_conv2_w);
    if (d->bn_conv2_b) hipFree(d->bn_conv2_b);
    if (d->bn_short_w) hipFree(d->bn_short_w);
    if (d->bn_short_b) hipFree(d->bn_short_b);
    free_block(d->pre_split);
    for (int i = 0; i < 7; ++i) free_block(d->blocks[i]);
    if (d->out_conv_w) hipFree(d->out_conv_w);
    if (d->out_conv_b) hipFree(d->out_conv_b);
    if (d->d_win) hipFree(d->d_win);
    if (d->d_win_sq) hipFree(d->d_win_sq);
    if (d->d_latent_f32) hipFree(d->d_latent_f32);
    if (d->d_buf_a) hipFree(d->d_buf_a);
    if (d->d_buf_b) hipFree(d->d_buf_b);
    if (d->d_buf_short) hipFree(d->d_buf_short);
    if (d->d_col) hipFree(d->d_col);
    if (d->d_left_in) hipFree(d->d_left_in);
    if (d->d_right_in) hipFree(d->d_right_in);
    if (d->d_spec) hipFree(d->d_spec);
    if (d->d_istft_frames) hipFree(d->d_istft_frames);
    if (d->d_pcm_chunk) hipFree(d->d_pcm_chunk);
    for (auto& entry : d->gemm_plans) {
        GemmPlan& plan = entry.second;
        if (plan.layoutB) hipblasLtMatrixLayoutDestroy(plan.layoutB);
        if (plan.layoutA) hipblasLtMatrixLayoutDestroy(plan.layoutA);
        if (plan.layoutC) hipblasLtMatrixLayoutDestroy(plan.layoutC);
        if (plan.desc) hipblasLtMatmulDescDestroy(plan.desc);
    }
    d->gemm_plans.clear();
    if (d->blas_ws) hipFree(d->blas_ws);
    if (d->blas) hipblasLtDestroy(d->blas);
    if (d->stream) hipStreamDestroy(d->stream);
    delete d;
}

int halo_decoder_decode(HaloDecoder* d, const float* latent, size_t frames,
                        float* pcm_stereo, size_t pcm_float_capacity,
                        HaloStatus* status) {
    if (!d || !latent || !pcm_stereo) {
        set_status(status, -1, "null argument");
        return -1;
    }
    const size_t needed = frames * kSamplesPerLatent * 2;
    if (pcm_float_capacity < needed) {
        set_status(status, -2, "pcm_float_capacity too small");
        return -2;
    }
    if (frames == 0) {
        set_status(status, 0, "ok");
        return 0;
    }

    const int total = static_cast<int>(frames);
    const int last = std::max(0, total - kChunkFrames);
    std::vector<int> starts;
    for (int s = 0; s < last; s += (kChunkFrames - kChunkOverlap)) starts.push_back(s);
    starts.push_back(last);

    int position = 0;
    for (int start : starts) {
        const int end = std::min(total, start + kChunkFrames);
        const int stable_end = (start == last) ? end : (end - kChunkOverlap / 2);
        if (stable_end * kSamplesPerLatent <= position) continue;

        const int T = end - start;
        d->decode_chunk_gpu(latent + static_cast<size_t>(start) * kLatentDim, T);

        const int src_off = position - start * kSamplesPerLatent;
        const int copy_samples = (stable_end - start) * kSamplesPerLatent - src_off;
        HALO_HIP_CHECK(hipMemcpyAsync(
            pcm_stereo + static_cast<size_t>(position) * 2,
            d->d_pcm_chunk + static_cast<size_t>(src_off) * 2,
            static_cast<size_t>(copy_samples) * 2 * sizeof(float),
            hipMemcpyDeviceToHost, d->stream));
        HALO_HIP_CHECK(hipStreamSynchronize(d->stream));
        position = stable_end * kSamplesPerLatent;
    }

    set_status(status, 0, "ok");
    return 0;
}

}  // extern "C"
