// High-precision W8A16 causal Qwen3.5 text encoders.
#include "halo_text_enc.h"
#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr int kLayers = 24;
constexpr int kVocab = 248320;
constexpr int kH = 1024;
constexpr int kInter = 3584;
constexpr int kHeadDim = 256;
constexpr float kEps = 1.0e-6f;
constexpr float kTheta = 10000000.0f;

__device__ __forceinline__ float f32(hip_bfloat16 v) { return static_cast<float>(v); }

struct GemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t b = nullptr, a = nullptr, c = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};
uint64_t gemm_key(int m, int n, int k, bool nt) {
    return (static_cast<uint64_t>(m) << 40) ^ (static_cast<uint64_t>(n) << 20) ^
           static_cast<uint64_t>(k) ^ (nt ? (1ULL << 63) : 0ULL);
}

bool gemm_bf16(hipblasLtHandle_t handle, std::unordered_map<uint64_t, GemmPlan>& cache,
               void* ws, size_t ws_size, const hip_bfloat16* a, const hip_bfloat16* b,
               hip_bfloat16* c, int m, int n, int k, bool nt, hipStream_t stream) {
    const uint64_t key = gemm_key(m, n, k, nt);
    auto it = cache.find(key);
    if (it == cache.end()) {
        GemmPlan p{};
        const hipblasOperation_t op_a = nt ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const hipblasOperation_t op_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != HIPBLAS_STATUS_SUCCESS) return false;
        if ((nt && hipblasLtMatrixLayoutCreate(&p.b, HIP_R_16BF, k, n, k) != HIPBLAS_STATUS_SUCCESS) ||
            (!nt && hipblasLtMatrixLayoutCreate(&p.b, HIP_R_16BF, n, k, n) != HIPBLAS_STATUS_SUCCESS) ||
            hipblasLtMatrixLayoutCreate(&p.a, HIP_R_16BF, k, m, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p.c, HIP_R_16BF, n, m, n) != HIPBLAS_STATUS_SUCCESS) return false;
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return false;
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &ws_size, sizeof(ws_size));
        hipblasLtMatmulHeuristicResult_t heur{};
        int count = 0;
        const auto status = hipblasLtMatmulAlgoGetHeuristic(handle, p.desc, p.b, p.a, p.c, p.c,
                                                             pref, 1, &heur, &count);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (status != HIPBLAS_STATUS_SUCCESS || count == 0) return false;
        p.algo = heur.algo;
        it = cache.emplace(key, p).first;
    }
    const float alpha = 1.0f, beta = 0.0f;
    const GemmPlan& p = it->second;
    return hipblasLtMatmul(handle, p.desc, &alpha, b, p.b, a, p.a, &beta, c, p.c, c, p.c,
                           &p.algo, ws, ws_size, stream) == HIPBLAS_STATUS_SUCCESS;
}

__global__ void dequant_kernel(const int8_t* q, const float* scale, hip_bfloat16* out,
                               size_t count, int cols) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = hip_bfloat16(static_cast<float>(q[i]) * scale[i / cols]);
}
__global__ void rmsnorm_kernel(const hip_bfloat16* x, const hip_bfloat16* w,
                               hip_bfloat16* y, int n, int width) {
    const int row = blockIdx.x;
    if (row >= n) return;
    __shared__ float sum[256];
    const hip_bfloat16* xr = x + static_cast<size_t>(row) * width;
    float v = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) { const float t = f32(xr[c]); v += t * t; }
    sum[threadIdx.x] = v;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s; s >>= 1) { if (threadIdx.x < s) sum[threadIdx.x] += sum[threadIdx.x + s]; __syncthreads(); }
    const float inv = rsqrtf(sum[0] / width + kEps);
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        y[static_cast<size_t>(row) * width + c] = hip_bfloat16(f32(xr[c]) * inv * (1.0f + f32(w[c])));
}
__global__ void add_kernel(hip_bfloat16* x, const hip_bfloat16* y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = hip_bfloat16(f32(x[i]) + f32(y[i]));
}
__global__ void swiglu_kernel(const hip_bfloat16* x, hip_bfloat16* y, int n, int inter) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(n) * inter) return;
    const int r = static_cast<int>(i / inter), c = static_cast<int>(i % inter);
    const hip_bfloat16* row = x + static_cast<size_t>(r) * 2 * inter;
    const float g = f32(row[c]), u = f32(row[inter + c]);
    y[i] = hip_bfloat16((g / (1.0f + expf(-g))) * u);
}

// Gated DeltaNet causal convolution and parameter extraction.
__global__ void gdn_prep(const hip_bfloat16* in, const hip_bfloat16* cw,
                         const float* alog, const float* dt, float* q, float* k,
                         float* v, hip_bfloat16* z, float* decay, float* beta, int n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n) * 6144;
    if (i < total) {
        const int ch = static_cast<int>(i % 6144), t = static_cast<int>(i / 6144);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) if (t - 3 + j >= 0)
            acc += f32(cw[static_cast<size_t>(ch) * 4 + j]) * f32(in[static_cast<size_t>(t - 3 + j) * 8224 + ch]);
        const float silu = acc / (1.0f + expf(-acc));
        if (ch < 2048) q[static_cast<size_t>(t) * 2048 + ch] = silu;
        else if (ch < 4096) k[static_cast<size_t>(t) * 2048 + ch - 2048] = silu;
        else v[static_cast<size_t>(t) * 2048 + ch - 4096] = silu;
        if (ch < 2048) z[static_cast<size_t>(t) * 2048 + ch] = in[static_cast<size_t>(t) * 8224 + 6144 + ch];
        if (ch < 16) {
            const float b = f32(in[static_cast<size_t>(t) * 8224 + 8192 + ch]);
            const float a = f32(in[static_cast<size_t>(t) * 8224 + 8208 + ch]) + dt[ch];
            const float sp = (a > 20.0f) ? a : log1pf(expf(a));
            decay[static_cast<size_t>(t) * 16 + ch] = expf(-expf(alog[ch]) * sp);
            beta[static_cast<size_t>(t) * 16 + ch] = 1.0f / (1.0f + expf(-b));
        }
    }
}
__global__ void gdn_norm_qk(const float* q, const float* k, float* qn, float* kn, int n) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= n || h >= 16) return;
    const size_t i = (static_cast<size_t>(t) * 16 + h) * 128 + d;
    __shared__ float sq[128], sk[128];
    sq[d] = q[i] * q[i]; sk[d] = k[i] * k[i]; __syncthreads();
    for (int s = 64; s; s >>= 1) { if (d < s) { sq[d] += sq[d + s]; sk[d] += sk[d + s]; } __syncthreads(); }
    qn[i] = q[i] * rsqrtf(sq[0] + kEps) * rsqrtf(128.0f);
    kn[i] = k[i] * rsqrtf(sk[0] + kEps);
}
__global__ void __launch_bounds__(32) gdn_scan(const float* q, const float* k, const float* v,
                                                const float* decay, const float* beta,
                                                float* out, int n) {
    const int head = blockIdx.x >> 2, col = (blockIdx.x & 3) * 32 + threadIdx.x;
    const int lane = threadIdx.x;
    float state[128];
    #pragma unroll
    for (int r = 0; r < 128; ++r) state[r] = 0.0f;
    __shared__ float sk[128], sq[128];
    for (int t = 0; t < n; ++t) {
        const size_t base = (static_cast<size_t>(t) * 16 + head) * 128;
        reinterpret_cast<float4*>(sk)[lane] = reinterpret_cast<const float4*>(k + base)[lane];
        reinterpret_cast<float4*>(sq)[lane] = reinterpret_cast<const float4*>(q + base)[lane];
        __builtin_amdgcn_wave_barrier();
        const float dec = decay[static_cast<size_t>(t) * 16 + head];
        float mem = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) { state[r] *= dec; mem = fmaf(state[r], sk[r], mem); }
        const float delta = (v[base + col] - mem) * beta[static_cast<size_t>(t) * 16 + head];
        float y = 0.0f;
        #pragma unroll 8
        for (int r = 0; r < 128; ++r) { state[r] = fmaf(sk[r], delta, state[r]); y = fmaf(state[r], sq[r], y); }
        out[base + col] = y;
    }
}
__global__ void gdn_gated(const float* y, const hip_bfloat16* z, const hip_bfloat16* w,
                          hip_bfloat16* out, int n) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (t >= n || h >= 16) return;
    const size_t i = (static_cast<size_t>(t) * 16 + h) * 128 + d;
    __shared__ float sq[128];
    sq[d] = y[i] * y[i]; __syncthreads();
    for (int s = 64; s; s >>= 1) { if (d < s) sq[d] += sq[d + s]; __syncthreads(); }
    const float zv = f32(z[i]);
    out[i] = hip_bfloat16(y[i] * rsqrtf(sq[0] / 128.0f + kEps) * f32(w[d]) * (zv / (1.0f + expf(-zv))));
}

__global__ void attn_prep(const hip_bfloat16* x, const hip_bfloat16* qw, const hip_bfloat16* kw,
                          hip_bfloat16* q, hip_bfloat16* gate, hip_bfloat16* k, hip_bfloat16* v, int n) {
    const int t = blockIdx.x, blk = blockIdx.y, d = threadIdx.x;
    if (t >= n) return;
    __shared__ float sum[256], vec[256];
    const hip_bfloat16* row = x + static_cast<size_t>(t) * 5120;
    const hip_bfloat16* nw;
    float val;
    if (blk < 8) { const hip_bfloat16* p = row + blk * 512; val = f32(p[d]); gate[(static_cast<size_t>(t) * 8 + blk) * 256 + d] = p[256 + d]; nw = qw; }
    else { const int h = blk - 8; val = f32(row + 4096 + h * 256 ? row[4096 + h * 256 + d] : row[d]); nw = kw; }
    sum[d] = val * val; __syncthreads();
    for (int s = 128; s; s >>= 1) { if (d < s) sum[d] += sum[d + s]; __syncthreads(); }
    vec[d] = val * rsqrtf(sum[0] / 256.0f + kEps) * (1.0f + f32(nw[d])); __syncthreads();
    float rot = vec[d];
    if (d < 64) {
        const int pair = d & 31;
        const float angle = static_cast<float>(t) * powf(kTheta, -static_cast<float>(2 * pair) / 64.0f);
        float sn, cs; sincosf(angle, &sn, &cs);
        rot = d < 32 ? vec[pair] * cs - vec[pair + 32] * sn : vec[pair + 32] * cs + vec[pair] * sn;
    }
    if (blk < 8) q[(static_cast<size_t>(t) * 8 + blk) * 256 + d] = hip_bfloat16(rot);
    else {
        const int h = blk - 8;
        k[(static_cast<size_t>(t) * 2 + h) * 256 + d] = hip_bfloat16(rot);
        v[(static_cast<size_t>(t) * 2 + h) * 256 + d] = row[4608 + h * 256 + d];
    }
}
__global__ void causal_attn(const hip_bfloat16* q, const hip_bfloat16* gate,
                            const hip_bfloat16* k, const hip_bfloat16* v,
                            hip_bfloat16* out, int n) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int i = blockIdx.x * 4 + warp, h = blockIdx.y;
    if (i >= n) return;
    const int kvh = h >> 2;
    const size_t qb = (static_cast<size_t>(i) * 8 + h) * 32 + lane;
    const uint4 qpack = reinterpret_cast<const uint4*>(q)[qb];
    const hip_bfloat16* qp = reinterpret_cast<const hip_bfloat16*>(&qpack);
    constexpr float scale = 1.4426950408889634f / 16.0f;
    float qf[8], acc[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) { qf[u] = f32(qp[u]) * scale; acc[u] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    const uint4* kp = reinterpret_cast<const uint4*>(k);
    const uint4* vp = reinterpret_cast<const uint4*>(v);
    for (int j = 0; j <= i; ++j) {
        const size_t ix = (static_cast<size_t>(j) * 2 + kvh) * 32 + lane;
        const uint4 pk = kp[ix], pv = vp[ix];
        const hip_bfloat16* kh = reinterpret_cast<const hip_bfloat16*>(&pk);
        const hip_bfloat16* vh = reinterpret_cast<const hip_bfloat16*>(&pv);
        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) dot = fmaf(qf[u], f32(kh[u]), dot);
        for (int d = 16; d; d >>= 1) dot += __shfl_xor(dot, d, 32);
        const float nm = fmaxf(m, dot), os = exp2f(m - nm), ns = exp2f(dot - nm);
        #pragma unroll
        for (int u = 0; u < 8; ++u) acc[u] = fmaf(ns, f32(vh[u]), acc[u] * os);
        l = l * os + ns; m = nm;
    }
    const uint4 gp = reinterpret_cast<const uint4*>(gate)[qb];
    const hip_bfloat16* gh = reinterpret_cast<const hip_bfloat16*>(&gp);
    uint4 op; hip_bfloat16* oh = reinterpret_cast<hip_bfloat16*>(&op);
    #pragma unroll
    for (int u = 0; u < 8; ++u) { const float g = f32(gh[u]); oh[u] = hip_bfloat16((acc[u] / l) / (1.0f + expf(-g))); }
    reinterpret_cast<uint4*>(out)[qb] = op;
}
__global__ void bf16_to_f32(const hip_bfloat16* x, float* y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f32(x[i]);
}

struct Linear { int8_t* q = nullptr; float* scale = nullptr; int rows = 0, cols = 0; };
struct Layer {
    bool full = false;
    hip_bfloat16 *in_norm = nullptr, *post_norm = nullptr;
    Linear qkv, o, qkvzba, gdn_out, gate_up, down;
    hip_bfloat16 *q_norm = nullptr, *k_norm = nullptr, *conv = nullptr, *gdn_norm = nullptr;
    float *alog = nullptr, *dt = nullptr;
};
void free_linear(Linear& l) { if (l.q) hipFree(l.q); if (l.scale) hipFree(l.scale); l = {}; }
void free_layer(Layer& l) {
    auto cf = [](auto*& p) { if (p) { hipFree(p); p = nullptr; } };
    cf(l.in_norm); cf(l.post_norm); cf(l.q_norm); cf(l.k_norm); cf(l.conv); cf(l.gdn_norm); cf(l.alog); cf(l.dt);
    free_linear(l.qkv); free_linear(l.o); free_linear(l.qkvzba); free_linear(l.gdn_out); free_linear(l.gate_up); free_linear(l.down);
}
bool upload_bf16(const HaloStFile& st, const std::string& name, hip_bfloat16** ptr, size_t bytes) {
    const auto* m = st.find(name);
    if (!m || m->off1 - m->off0 != bytes) return false;
    if (hipMalloc(reinterpret_cast<void**>(ptr), bytes) != hipSuccess) return false;
    if (hipMemcpy(*ptr, st.data_base + m->off0, bytes, hipMemcpyHostToDevice) != hipSuccess) { hipFree(*ptr); *ptr = nullptr; return false; }
    return true;
}
bool upload_float(const HaloStFile& st, const std::string& name, float** ptr, size_t count) {
    const auto* m = st.find(name);
    if (!m || m->off1 - m->off0 != count * sizeof(float)) return false;
    if (hipMalloc(reinterpret_cast<void**>(ptr), count * sizeof(float)) != hipSuccess) return false;
    if (hipMemcpy(*ptr, st.data_base + m->off0, count * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) { hipFree(*ptr); *ptr = nullptr; return false; }
    return true;
}
bool upload_linear(const HaloStFile& st, const std::string& stem, Linear& l, int rows, int cols) {
    const auto* qw = st.find(stem + ".qweight");
    const auto* sc = st.find(stem + ".scale");
    if (!qw || !sc || qw->off1 - qw->off0 != static_cast<size_t>(rows) * cols ||
        sc->off1 - sc->off0 != static_cast<size_t>(rows) * sizeof(float)) return false;
    if (hipMalloc(reinterpret_cast<void**>(&l.q), static_cast<size_t>(rows) * cols) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&l.scale), static_cast<size_t>(rows) * sizeof(float)) != hipSuccess) return false;
    if (hipMemcpy(l.q, st.data_base + qw->off0, static_cast<size_t>(rows) * cols, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(l.scale, st.data_base + sc->off0, static_cast<size_t>(rows) * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    l.rows = rows; l.cols = cols;
    return true;
}
}  // namespace

struct HaloTextEncoder {
    HaloStFile st;
    hipStream_t stream = nullptr;
    hipblasLtHandle_t blas = nullptr;
    std::unordered_map<uint64_t, GemmPlan> plans;
    void* ws = nullptr;
    size_t ws_size = 16 * 1024 * 1024;
    const hip_bfloat16* embed[2] = {nullptr, nullptr};
    hip_bfloat16* final_norm[2] = {nullptr, nullptr};
    Layer layers[2][kLayers]{};
    hip_bfloat16 *d_hidden = nullptr, *d_norm = nullptr, *d_proj = nullptr, *d_mid = nullptr;
    hip_bfloat16 *d_attn = nullptr, *d_gate = nullptr, *d_k = nullptr, *d_v = nullptr;
    hip_bfloat16 *d_z = nullptr;
    float *d_qraw = nullptr, *d_kraw = nullptr, *d_vraw = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    float *d_gdn_y = nullptr, *d_decay = nullptr, *d_beta = nullptr, *d_out_f32 = nullptr;
    hip_bfloat16* d_w_bf16 = nullptr;
    int allocated = 0;

    bool ensure(int n) {
        if (n <= allocated) return true;
        auto cf = [](auto*& p) { if (p) { hipFree(p); p = nullptr; } };
        cf(d_hidden); cf(d_norm); cf(d_proj); cf(d_mid); cf(d_attn); cf(d_gate); cf(d_k); cf(d_v); cf(d_z);
        cf(d_qraw); cf(d_kraw); cf(d_vraw); cf(d_qn); cf(d_kn); cf(d_gdn_y); cf(d_decay); cf(d_beta); cf(d_out_f32);
        const size_t nh = static_cast<size_t>(n) * kH;
        const size_t n2h = static_cast<size_t>(n) * 2048;
        if (hipMalloc(&d_hidden, nh * sizeof(hip_bfloat16)) != hipSuccess || hipMalloc(&d_norm, nh * sizeof(hip_bfloat16)) != hipSuccess ||
            hipMalloc(&d_proj, static_cast<size_t>(n) * 8224 * sizeof(hip_bfloat16)) != hipSuccess ||
            hipMalloc(&d_mid, static_cast<size_t>(n) * 2 * kInter * sizeof(hip_bfloat16)) != hipSuccess ||
            hipMalloc(&d_attn, n2h * sizeof(hip_bfloat16)) != hipSuccess || hipMalloc(&d_gate, n2h * sizeof(hip_bfloat16)) != hipSuccess ||
            hipMalloc(&d_k, static_cast<size_t>(n) * 512 * sizeof(hip_bfloat16)) != hipSuccess ||
            hipMalloc(&d_v, static_cast<size_t>(n) * 512 * sizeof(hip_bfloat16)) != hipSuccess ||
            hipMalloc(&d_z, n2h * sizeof(hip_bfloat16)) != hipSuccess ||
            hipMalloc(&d_qraw, n2h * sizeof(float)) != hipSuccess || hipMalloc(&d_kraw, n2h * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_vraw, n2h * sizeof(float)) != hipSuccess || hipMalloc(&d_qn, n2h * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_kn, n2h * sizeof(float)) != hipSuccess || hipMalloc(&d_gdn_y, n2h * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_decay, static_cast<size_t>(n) * 16 * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_beta, static_cast<size_t>(n) * 16 * sizeof(float)) != hipSuccess ||
            hipMalloc(&d_out_f32, nh * sizeof(float)) != hipSuccess) return false;
        allocated = n;
        return true;
    }

    bool run(int tower, const int32_t* ids, int n, float* out) {
        if (!ids || !out || n <= 0 || n > 2048 || !ensure(n)) return false;
        std::vector<hip_bfloat16> host_emb(static_cast<size_t>(n) * kH);
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= kVocab) return false;
            std::memcpy(host_emb.data() + static_cast<size_t>(i) * kH,
                        embed[tower] + static_cast<size_t>(ids[i]) * kH, kH * sizeof(hip_bfloat16));
        }
        bool ok = hipMemcpyAsync(d_hidden, host_emb.data(), host_emb.size() * sizeof(hip_bfloat16),
                                 hipMemcpyHostToDevice, stream) == hipSuccess;
        if (ok) {
            for (int li = 0; li < kLayers && ok; ++li) {
                Layer& l = layers[tower][li];
                rmsnorm_kernel<<<n, 256, 0, stream>>>(d_hidden, l.in_norm, d_norm, n, kH);
                Linear& attn = l.full ? l.qkv : l.qkvzba;
                const size_t wcount = static_cast<size_t>(attn.rows) * attn.cols;
                dequant_kernel<<<(wcount + 255) / 256, 256, 0, stream>>>(attn.q, attn.scale, d_w_bf16, wcount, attn.cols);
                ok = gemm_bf16(blas, plans, ws, ws_size, d_norm, d_w_bf16, d_proj, n, attn.rows, kH, true, stream);
                if (!ok) break;
                if (l.full) {
                    attn_prep<<<dim3(n, 10), 256, 0, stream>>>(d_proj, l.q_norm, l.k_norm, d_attn, d_gate, d_k, d_v, n);
                    causal_attn<<<dim3((n + 3) / 4, 8), 128, 0, stream>>>(d_attn, d_gate, d_k, d_v, d_z, n);
                    const size_t oc = static_cast<size_t>(l.o.rows) * l.o.cols;
                    dequant_kernel<<<(oc + 255) / 256, 256, 0, stream>>>(l.o.q, l.o.scale, d_w_bf16, oc, l.o.cols);
                    ok = gemm_bf16(blas, plans, ws, ws_size, d_z, d_w_bf16, d_norm, n, kH, 2048, true, stream);
                } else {
                    const size_t conv_n = static_cast<size_t>(n) * 6144;
                    gdn_prep<<<(conv_n + 255) / 256, 256, 0, stream>>>(d_proj, l.conv, l.alog, l.dt, d_qraw, d_kraw, d_vraw, d_z, d_decay, d_beta, n);
                    gdn_norm_qk<<<dim3(n, 16), 128, 0, stream>>>(d_qraw, d_kraw, d_qn, d_kn, n);
                    gdn_scan<<<64, 32, 0, stream>>>(d_qn, d_kn, d_vraw, d_decay, d_beta, d_gdn_y, n);
                    gdn_gated<<<dim3(n, 16), 128, 0, stream>>>(d_gdn_y, d_z, l.gdn_norm, d_attn, n);
                    const size_t oc = static_cast<size_t>(l.gdn_out.rows) * l.gdn_out.cols;
                    dequant_kernel<<<(oc + 255) / 256, 256, 0, stream>>>(l.gdn_out.q, l.gdn_out.scale, d_w_bf16, oc, l.gdn_out.cols);
                    ok = gemm_bf16(blas, plans, ws, ws_size, d_attn, d_w_bf16, d_norm, n, kH, 2048, true, stream);
                }
                if (!ok) break;
                add_kernel<<<(static_cast<size_t>(n) * kH + 255) / 256, 256, 0, stream>>>(d_hidden, d_norm, static_cast<size_t>(n) * kH);
                rmsnorm_kernel<<<n, 256, 0, stream>>>(d_hidden, l.post_norm, d_norm, n, kH);
                const size_t gc = static_cast<size_t>(l.gate_up.rows) * l.gate_up.cols;
                dequant_kernel<<<(gc + 255) / 256, 256, 0, stream>>>(l.gate_up.q, l.gate_up.scale, d_w_bf16, gc, l.gate_up.cols);
                ok = gemm_bf16(blas, plans, ws, ws_size, d_norm, d_w_bf16, d_mid, n, 2 * kInter, kH, true, stream);
                if (!ok) break;
                swiglu_kernel<<<(static_cast<size_t>(n) * kInter + 255) / 256, 256, 0, stream>>>(d_mid, d_proj, n, kInter);
                const size_t dc = static_cast<size_t>(l.down.rows) * l.down.cols;
                dequant_kernel<<<(dc + 255) / 256, 256, 0, stream>>>(l.down.q, l.down.scale, d_w_bf16, dc, l.down.cols);
                ok = gemm_bf16(blas, plans, ws, ws_size, d_proj, d_w_bf16, d_norm, n, kH, kInter, true, stream);
                if (ok) add_kernel<<<(static_cast<size_t>(n) * kH + 255) / 256, 256, 0, stream>>>(d_hidden, d_norm, static_cast<size_t>(n) * kH);
            }
            if (ok) {
                rmsnorm_kernel<<<n, 256, 0, stream>>>(d_hidden, final_norm[tower], d_norm, n, kH);
                bf16_to_f32<<<(static_cast<size_t>(n) * kH + 255) / 256, 256, 0, stream>>>(d_norm, d_out_f32, static_cast<size_t>(n) * kH);
                ok = hipMemcpyAsync(out, d_out_f32, static_cast<size_t>(n) * kH * sizeof(float),
                                    hipMemcpyDeviceToHost, stream) == hipSuccess;
            }
        }
        return ok && hipStreamSynchronize(stream) == hipSuccess;
    }
};

extern "C" {
HaloTextEncoder* halo_text_enc_create(const char* path) {
    if (!path) return nullptr;
    auto* e = new HaloTextEncoder();
    if (!e->st.open_file(path) || hipStreamCreate(&e->stream) != hipSuccess ||
        hipblasLtCreate(&e->blas) != HIPBLAS_STATUS_SUCCESS || hipMalloc(&e->ws, e->ws_size) != hipSuccess ||
        hipMalloc(&e->d_w_bf16, static_cast<size_t>(8224) * kH * sizeof(hip_bfloat16)) != hipSuccess) {
        halo_text_enc_destroy(e); return nullptr;
    }
    bool ok = true;
    const char* prefixes[2] = {"prompt_encoder.", "lyrics_encoder."};
    for (int t = 0; t < 2 && ok; ++t) {
        const std::string pfx(prefixes[t]);
        const auto* emb = e->st.find(pfx + "embed_tokens.weight");
        const auto* norm = e->st.find(pfx + "norm.weight");
        if (!emb || emb->shape != std::vector<int64_t>{kVocab, kH} || emb->off1 - emb->off0 != static_cast<size_t>(kVocab) * kH * 2 ||
            !norm || norm->off1 - norm->off0 != kH * 2) { ok = false; break; }
        e->embed[t] = reinterpret_cast<const hip_bfloat16*>(e->st.data_base + emb->off0);
        ok = upload_bf16(e->st, pfx + "norm.weight", &e->final_norm[t], kH * sizeof(hip_bfloat16));
        for (int i = 0; i < kLayers && ok; ++i) {
            Layer& l = e->layers[t][i];
            const std::string lp = pfx + "transformer.layers." + std::to_string(i) + ".";
            l.full = ((i + 1) % 4 == 0);
            ok = upload_bf16(e->st, lp + "input_layernorm.weight", &l.in_norm, kH * 2) &&
                 upload_bf16(e->st, lp + "post_attention_layernorm.weight", &l.post_norm, kH * 2) &&
                 upload_linear(e->st, lp + "mlp.gate_up_proj", l.gate_up, 2 * kInter, kH) &&
                 upload_linear(e->st, lp + "mlp.down_proj", l.down, kH, kInter);
            if (l.full) {
                ok = ok && upload_linear(e->st, lp + "self_attn.qkv_proj", l.qkv, 5120, kH) &&
                     upload_linear(e->st, lp + "self_attn.o_proj", l.o, kH, 2048) &&
                     upload_bf16(e->st, lp + "self_attn.q_norm.weight", &l.q_norm, kHeadDim * 2) &&
                     upload_bf16(e->st, lp + "self_attn.k_norm.weight", &l.k_norm, kHeadDim * 2);
            } else {
                ok = ok && upload_linear(e->st, lp + "linear_attn.in_proj_qkvzba", l.qkvzba, 8224, kH) &&
                     upload_linear(e->st, lp + "linear_attn.out_proj", l.gdn_out, kH, 2048) &&
                     upload_bf16(e->st, lp + "linear_attn.conv1d.weight", &l.conv, 6144 * 4 * 2) &&
                     upload_bf16(e->st, lp + "linear_attn.norm.weight", &l.gdn_norm, 128 * 2) &&
                     upload_float(e->st, lp + "linear_attn.A_log", &l.alog, 16) &&
                     upload_float(e->st, lp + "linear_attn.dt_bias", &l.dt, 16);
            }
        }
    }
    if (!ok) { halo_text_enc_destroy(e); return nullptr; }
    return e;
}
void halo_text_enc_destroy(HaloTextEncoder* e) {
    if (!e) return;
    auto cf = [](auto*& p) { if (p) { hipFree(p); p = nullptr; } };
    for (int t = 0; t < 2; ++t) {
        cf(e->final_norm[t]);
        for (auto& l : e->layers[t]) free_layer(l);
    }
    cf(e->d_hidden); cf(e->d_norm); cf(e->d_proj); cf(e->d_mid); cf(e->d_attn); cf(e->d_gate); cf(e->d_k); cf(e->d_v); cf(e->d_z);
    cf(e->d_qraw); cf(e->d_kraw); cf(e->d_vraw); cf(e->d_qn); cf(e->d_kn); cf(e->d_gdn_y); cf(e->d_decay); cf(e->d_beta); cf(e->d_out_f32);
    cf(e->d_w_bf16); cf(e->ws);
    for (auto& kv : e->plans) {
        if (kv.second.b) hipblasLtMatrixLayoutDestroy(kv.second.b);
        if (kv.second.a) hipblasLtMatrixLayoutDestroy(kv.second.a);
        if (kv.second.c) hipblasLtMatrixLayoutDestroy(kv.second.c);
        if (kv.second.desc) hipblasLtMatmulDescDestroy(kv.second.desc);
    }
    if (e->blas) hipblasLtDestroy(e->blas);
    if (e->stream) hipStreamDestroy(e->stream);
    delete e;
}
int halo_text_enc_encode_prompt(HaloTextEncoder* e, const int32_t* ids, int len, float* out) {
    return e && e->run(0, ids, len, out) ? 0 : -1;
}
int halo_text_enc_encode_lyrics(HaloTextEncoder* e, const int32_t* ids, int len, float* out) {
    return e && e->run(1, ids, len, out) ? 0 : -1;
}
}  // extern "C"
