#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace halo_lm_ops {
namespace {
constexpr int kWave = 32;
constexpr int kHidden = 2048;
constexpr float kRmsEps = 1.0e-6f;

__device__ __forceinline__ float wave_sum(float x) {
    for (int d = kWave / 2; d; d >>= 1) x += __shfl_xor(x, d, kWave);
    return x;
}

__device__ __forceinline__ float bf16f(const hip_bfloat16 x) {
    return static_cast<float>(x);
}

// High-throughput W8A16 GEMV on gfx1151:
// 1 block of 128 threads (4 wave32s) computes 4 rows simultaneously,
// caching input vector x[cols] in LDS once per block (when cols <= 6144 -> 12 KiB LDS)
// so all 4 warps share x in LDS with zero redundant LPDDR5X x-reads, and each wave32
// streams 16-byte int4 weight chunks with 2x unrolled accumulation.
__global__ __launch_bounds__(128) void w8a16_gemv_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;

    __shared__ uint4 s_x[6144 / 8];  // 12 KiB LDS (fits cols=2048 and cols=6144)
    const int vec8_cols = cols >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = threadIdx.x; c < vec8_cols; c += 128) {
        s_x[c] = x_vec[c];
    }
    __syncthreads();

    if (row >= rows) return;
    float acc = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const int vec16_cols = cols >> 4;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 x0 = s_x[chunk * 2];
        const uint4 x1 = s_x[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += static_cast<float>(q[i]) * bf16f(xv0[i]);
            acc += static_cast<float>(q[i + 8]) * bf16f(xv1[i]);
        }
    }
    acc = wave_sum(acc) * scale[row];
    if (lane == 0) y[row] = hip_bfloat16(acc);
}

__global__ void rmsnorm_kernel(const hip_bfloat16* x, const hip_bfloat16* weight,
                               hip_bfloat16* y, int rows, int cols, bool centered) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float partial[256];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = bf16f(x[static_cast<size_t>(row) * cols + c]);
        sum += v * v;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / static_cast<float>(cols) + kRmsEps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const size_t idx = static_cast<size_t>(row) * cols + c;
        const float wt = bf16f(weight[c]) + (centered ? 1.0f : 0.0f);
        y[idx] = hip_bfloat16((bf16f(x[idx]) * inv) * wt);
    }
}

__global__ void swiglu_kernel(const hip_bfloat16* gate_up, hip_bfloat16* y,
                              int n, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * width) return;
    const int row = i / width;
    const int c = i % width;
    const float g = bf16f(gate_up[static_cast<size_t>(row) * width * 2 + c]);
    const float u = bf16f(gate_up[static_cast<size_t>(row) * width * 2 + width + c]);
    y[i] = hip_bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void loop_injection_kernel(const hip_bfloat16* hidden,
                                      const hip_bfloat16* projection,
                                      const float* scale, const float* decay,
                                      const float* initial_state,
                                      const int32_t* pos, int first_visit,
                                      float* saved_write, hip_bfloat16* out, int width) {
    const int lane = threadIdx.x;
    __shared__ float h[2048];
    __shared__ float write[2048];
    for (int j = lane; j < width; j += blockDim.x) h[j] = bf16f(hidden[j]);
    __syncthreads();
    if (first_visit) {
        for (int c = lane; c < width; c += blockDim.x) {
            float val = 0.0f;
            for (int j = 0; j < width; ++j)
                val += bf16f(projection[static_cast<size_t>(c) * width + j]) * h[j];
            saved_write[c] = val * scale[c];
        }
    }
    __syncthreads();
    for (int j = lane; j < width; j += blockDim.x) write[j] = saved_write[j];
    __syncthreads();
    float dot_rw = 0.0f;
    float dot_ww = 0.0f;
    for (int j = lane; j < width; j += blockDim.x) {
        const float state = first_visit
            ? initial_state[static_cast<size_t>(*pos) * width + j]
            : h[j];
        const float r = state * decay[j];
        dot_rw += r * write[j];
        dot_ww += write[j] * write[j];
    }
    __shared__ float reductions[512];
    reductions[lane] = dot_rw;
    reductions[lane + blockDim.x] = dot_ww;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride) {
            reductions[lane] += reductions[lane + stride];
            reductions[lane + blockDim.x] += reductions[lane + blockDim.x + stride];
        }
        __syncthreads();
    }
    const float coeff = reductions[0] / (reductions[blockDim.x] + 1.0e-6f);
    for (int c = lane; c < width; c += blockDim.x) {
        const float state = first_visit
            ? initial_state[static_cast<size_t>(*pos) * width + c]
            : h[c];
        const float retained = state * decay[c];
        out[c] = hip_bfloat16((retained - coeff * write[c]) + write[c]);
    }
}

// One block handles one 128x128 FP32 recurrent matrix. Threads are assigned
// by value-column; each computes the exact recurrent update without atomics.
__global__ void gdn_recurrent_kernel(
    float* __restrict__ state, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    const hip_bfloat16* __restrict__ z, const hip_bfloat16* __restrict__ norm_weight,
    hip_bfloat16* __restrict__ out, int heads) {
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    if (head >= heads || col >= 128) return;
    __shared__ float norm_sum[128];
    __shared__ float q_values[128];
    __shared__ float k_values[128];
    q_values[col] = q[head * 128 + col];
    k_values[col] = k[head * 128 + col];
    norm_sum[col] = q_values[col] * q_values[col];
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (col < stride) norm_sum[col] += norm_sum[col + stride];
        __syncthreads();
    }
    const float q_inv = rsqrtf(norm_sum[0] + kRmsEps) * rsqrtf(128.0f);
    norm_sum[col] = k_values[col] * k_values[col];
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (col < stride) norm_sum[col] += norm_sum[col + stride];
        __syncthreads();
    }
    const float k_inv = rsqrtf(norm_sum[0] + kRmsEps);
    q_values[col] *= q_inv;
    k_values[col] *= k_inv;
    __syncthreads();
    float* sh = state + static_cast<size_t>(head) * 128 * 128;
    const float decay = expf(g[head]);
    const float b = beta[head];
    float memory = 0.0f;
    for (int r = 0; r < 128; ++r) {
        const size_t idx = static_cast<size_t>(r) * 128 + col;
        const float prior = sh[idx] * decay;
        sh[idx] = prior;
        memory += prior * k_values[r];
    }
    const float delta = (v[head * 128 + col] - memory) * b;
    for (int r = 0; r < 128; ++r) {
        const size_t idx = static_cast<size_t>(r) * 128 + col;
        sh[idx] += k_values[r] * delta;
    }
    float y = 0.0f;
    for (int r = 0; r < 128; ++r) y += sh[static_cast<size_t>(r) * 128 + col] * q_values[r];
    // Gated RMSNorm is performed on the vector across each head by this block.
    norm_sum[col] = y * y;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (col < stride) norm_sum[col] += norm_sum[col + stride];
        __syncthreads();
    }
    const float zval = bf16f(z[head * 128 + col]);
    const float silu_z = zval / (1.0f + expf(-zval));
    const float normalized = y * rsqrtf(norm_sum[0] / 128.0f + kRmsEps)
                           * bf16f(norm_weight[col]) * silu_z;
    out[head * 128 + col] = hip_bfloat16(normalized);
}

__global__ void rope_partial_kernel(hip_bfloat16* q, hip_bfloat16* k,
                                    const int32_t* position, int q_heads,
                                    int kv_heads, int head_dim, float theta) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int rotary_pairs = 32;
    if (pair >= rotary_pairs) return;
    const int p = *position;
    const float inv = powf(theta, -static_cast<float>(2 * pair) / 64.0f);
    const float angle = static_cast<float>(p) * inv;
    const float cs = cosf(angle), sn = sinf(angle);
    for (int h = 0; h < q_heads; ++h) {
        hip_bfloat16* v = q + h * head_dim;
        const float a = bf16f(v[pair]), b = bf16f(v[pair + 32]);
        v[pair] = hip_bfloat16(a * cs - b * sn);
        v[pair + 32] = hip_bfloat16(b * cs + a * sn);
    }
    for (int h = 0; h < kv_heads; ++h) {
        hip_bfloat16* v = k + h * head_dim;
        const float a = bf16f(v[pair]), b = bf16f(v[pair + 32]);
        v[pair] = hip_bfloat16(a * cs - b * sn);
        v[pair + 32] = hip_bfloat16(b * cs + a * sn);
    }
}

// ---------------------------------------------------------------------------
// Split-K Wave32 FlashDecoding for Qwen3.5 GQA (8 Q heads / 2 KV heads, D=256)
// Stage 1: Grid = (kGqaSplits=16, q_heads=8) = 128 blocks across 40 CUs!
//   Each block is 1 wave32 (32 threads): each lane owns 8 consecutive dims via uint4.
//   ZERO __syncthreads()! Uses __shfl_xor + exp2f() hardware v_exp_f32.
//   Writes partial (m, l, acc[256]) into partial_buf[q_heads * kGqaSplits * 258].
// Stage 2: Grid = (q_heads=8), Block = 256 threads:
//   Combines the 16 splits via exact log-sum-exp and applies sigmoid(gate) epilogue.
// ---------------------------------------------------------------------------
constexpr int kGqaSplits = 16;
constexpr int kGqaPartialStride = 258;  // [0]=m, [1]=l, [2..257]=acc[0..255]

__global__ void __launch_bounds__(32) gqa_splitk_stage1_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ key_cache,
    const hip_bfloat16* __restrict__ value_cache,
    const int32_t* __restrict__ seq_len,
    float* __restrict__ partial_buf,
    int q_heads, int kv_heads, int max_seq) {
    const int split = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31
    if (head >= q_heads) return;

    const int len = *seq_len;
    const int chunk = (len + kGqaSplits - 1) / kGqaSplits;
    const int t0 = split * chunk;
    const int t1 = (t0 + chunk < len) ? (t0 + chunk) : len;

    float* p_out = partial_buf + static_cast<size_t>(head * kGqaSplits + split) * kGqaPartialStride;
    if (t0 >= len) {
        if (lane == 0) {
            p_out[0] = -1.0e30f;
            p_out[1] = 0.0f;
        }
        return;
    }

    const int kvh = head / (q_heads / kv_heads);
    const uint4 q_pack = reinterpret_cast<const uint4*>(q)[head * 32 + lane];
    const hip_bfloat16* qp = reinterpret_cast<const hip_bfloat16*>(&q_pack);

    constexpr float kScaleLog2E = (1.0f / 16.0f) * 1.4426950408889634f;
    float qf[8], acc[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        qf[u] = bf16f(qp[u]) * kScaleLog2E;
        acc[u] = 0.0f;
    }

    float m = -1.0e30f;
    float l = 0.0f;

    const uint4* k8 = reinterpret_cast<const uint4*>(key_cache) + static_cast<size_t>(kvh) * max_seq * 32;
    const uint4* v8 = reinterpret_cast<const uint4*>(value_cache) + static_cast<size_t>(kvh) * max_seq * 32;

    for (int t = t0; t < t1; ++t) {
        const size_t idx8 = static_cast<size_t>(t) * 32 + lane;
        const uint4 kp = k8[idx8];
        const uint4 vp = v8[idx8];
        const hip_bfloat16* kh = reinterpret_cast<const hip_bfloat16*>(&kp);
        const hip_bfloat16* vh = reinterpret_cast<const hip_bfloat16*>(&vp);

        float dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) dot = fmaf(qf[u], bf16f(kh[u]), dot);
        dot = wave_sum(dot);

        const float nm = fmaxf(m, dot);
        const float os = exp2f(m - nm);
        const float ns = exp2f(dot - nm);
        #pragma unroll
        for (int u = 0; u < 8; ++u) acc[u] = fmaf(ns, bf16f(vh[u]), acc[u] * os);
        l = l * os + ns;
        m = nm;
    }

    if (lane == 0) {
        p_out[0] = m;
        p_out[1] = l;
    }
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        p_out[2 + lane * 8 + u] = acc[u];
    }
}

__global__ void __launch_bounds__(256) gqa_splitk_stage2_kernel(
    const float* __restrict__ partial_buf,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ out,
    int q_heads) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;  // 0..255
    if (head >= q_heads) return;

    const float* base = partial_buf + static_cast<size_t>(head * kGqaSplits) * kGqaPartialStride;
    float m_max = -1.0e30f;
    for (int s = 0; s < kGqaSplits; ++s) {
        const float ms = base[s * kGqaPartialStride + 0];
        if (ms > m_max) m_max = ms;
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < kGqaSplits; ++s) {
        const float* ps = base + s * kGqaPartialStride;
        const float ls = ps[1];
        if (ls > 0.0f) {
            const float w = exp2f(ps[0] - m_max);
            l_sum += ls * w;
            acc += ps[2 + d] * w;
        }
    }

    const float gv = bf16f(gate[head * 256 + d]);
    const float sig_g = 1.0f / (1.0f + expf(-gv));
    out[head * 256 + d] = hip_bfloat16((acc / l_sum) * sig_g);
}
}  // namespace

void launch_w8a16_gemv(const int8_t* w, const float* scale, const hip_bfloat16* x,
                       hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    w8a16_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(w, scale, x, y, rows, cols);
}
void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight, hip_bfloat16* y,
                    int rows, int cols, bool centered, hipStream_t stream) {
    rmsnorm_kernel<<<dim3(rows), dim3(256), 0, stream>>>(x, weight, y, rows, cols, centered);
}
void launch_swiglu(const hip_bfloat16* gate_up, hip_bfloat16* y, int rows, int width, hipStream_t stream) {
    swiglu_kernel<<<dim3((rows * width + 255) / 256), dim3(256), 0, stream>>>(gate_up, y, rows, width);
}
void launch_loop_injection(const hip_bfloat16* hidden, const hip_bfloat16* projection,
                           const float* scale, const float* decay, const float* initial_state,
                           const int32_t* position, bool first_visit, float* saved_write,
                           hip_bfloat16* out, hipStream_t stream) {
    loop_injection_kernel<<<dim3(1), dim3(256), 0, stream>>>(hidden, projection, scale, decay,
        initial_state, position, first_visit ? 1 : 0, saved_write, out, kHidden);
}
void launch_gdn_recurrent(float* state, const float* q, const float* k, const float* v,
                          const float* g, const float* beta, const hip_bfloat16* z,
                          const hip_bfloat16* norm_weight, hip_bfloat16* out,
                          int heads, hipStream_t stream) {
    gdn_recurrent_kernel<<<dim3(heads), dim3(128), 0, stream>>>(state, q, k, v, g, beta, z, norm_weight, out, heads);
}
void launch_rope_partial(hip_bfloat16* q, hip_bfloat16* k, const int32_t* position,
                         int q_heads, int kv_heads, int head_dim, hipStream_t stream) {
    rope_partial_kernel<<<dim3(1), dim3(32), 0, stream>>>(q, k, position, q_heads, kv_heads, head_dim, 10000000.0f);
}
void launch_gqa_decode(const hip_bfloat16* q, const hip_bfloat16* gate,
                       const hip_bfloat16* key_cache, const hip_bfloat16* value_cache,
                       const int32_t* seq_len, float* partial_buf, hip_bfloat16* out,
                       int q_heads, int kv_heads, int max_seq, int /*head_dim*/, hipStream_t stream) {
    gqa_splitk_stage1_kernel<<<dim3(kGqaSplits, q_heads), dim3(32), 0, stream>>>(
        q, key_cache, value_cache, seq_len, partial_buf, q_heads, kv_heads, max_seq);
    gqa_splitk_stage2_kernel<<<dim3(q_heads), dim3(256), 0, stream>>>(
        partial_buf, gate, out, q_heads);
}
// ---------------------------------------------------------------------------
// Ultra-fast Coalesced U4A16 (g=32 asymmetric) Wave32 GEMV for Max-Speed LM
// Weight layout:
//   qw:     U8  [rows, cols / 2]   (each group of 32 weights = 16 bytes = 1 uint4!)
//   scales: F16 [rows, cols / 32]
//   mins:   F16 [rows, cols / 32]
// 1 block = 128 threads (4 wave32s = 4 rows), caches x[cols] in LDS (12 KiB max).
// Each lane loads 1 uint4 = 16 bytes = 32 INT4 weights = 1 exact group!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void u4a16_g32_gemv_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;

    __shared__ uint4 s_x[6144 / 8];  // 12 KiB LDS
    const int vec8_cols = cols >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = threadIdx.x; c < vec8_cols; c += 128) s_x[c] = x_vec[c];
    __syncthreads();

    if (row >= rows) return;
    const int num_groups = cols >> 5;  // cols / 32
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * num_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const uint4 packed = w_row[g];
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed);
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);

        // Group g covers 32 elements = 4 uint4 vectors in s_x
        float g_dot = 0.0f;
        float x_sum = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 xv = s_x[g * 4 + u];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t b = bytes[u * 4 + j];
                const float q0 = static_cast<float>(b & 0x0Fu);
                const float q1 = static_cast<float>(b >> 4);
                const float x0 = bf16f(xp[2 * j]);
                const float x1 = bf16f(xp[2 * j + 1]);
                g_dot = fmaf(q0, x0, g_dot);
                g_dot = fmaf(q1, x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = hip_bfloat16(acc);
}
__global__ void w8a16_dequant_kernel(const int8_t* w, const float* scale,
                                     hip_bfloat16* out, size_t count, int cols) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int row = static_cast<int>(i / static_cast<size_t>(cols));
    out[i] = hip_bfloat16(static_cast<float>(w[i]) * scale[row]);
}

// 4 warps per block (4 rows), caching x[2048] in LDS once per block!
__global__ __launch_bounds__(128) void tied_vocab_gemv_kernel(
    const hip_bfloat16* __restrict__ weight, const hip_bfloat16* __restrict__ x,
    float* __restrict__ logits, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;

    __shared__ uint4 s_x[2048 / 8];  // 4 KiB LDS
    const int vec8_cols = cols >> 3;
    const auto* input = reinterpret_cast<const uint4*>(x);
    for (int c = threadIdx.x; c < vec8_cols; c += 128) s_x[c] = input[c];
    __syncthreads();

    if (row >= rows) return;
    float sum = 0.0f;
    const auto* weights = reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row) * cols);
    for (int c = lane; c < vec8_cols; c += 32) {
        const uint4 wv = weights[c];
        const uint4 xv = s_x[c];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&wv);
        const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += bf16f(wp[i]) * bf16f(xp[i]);
    }
    sum = wave_sum(sum);
    if (lane == 0) logits[row] = sum;
}

__global__ void argmax_kernel(const float* values, int* result, int count) {
    __shared__ float best_value[256];
    __shared__ int best_index[256];
    const int lane = threadIdx.x;
    float value = -INFINITY;
    int index = 0;
    for (int i = lane; i < count; i += blockDim.x) {
        const float candidate = values[i];
        if (candidate > value) { value = candidate; index = i; }
    }
    best_value[lane] = value;
    best_index[lane] = index;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride && best_value[lane + stride] > best_value[lane]) {
            best_value[lane] = best_value[lane + stride];
            best_index[lane] = best_index[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) *result = best_index[0];
}

__global__ void gdn_parameter_kernel(const float* a, const float* b,
                                     const float* a_log, const float* dt_bias,
                                     float* g, float* beta, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float softplus = fmaxf(a[i] + dt_bias[i], 0.0f) + log1pf(expf(-fabsf(a[i] + dt_bias[i])));
    g[i] = -expf(a_log[i]) * softplus;
    beta[i] = 1.0f / (1.0f + expf(-b[i]));
}

__global__ void conv1d_silu_kernel(const float* input, const float* weight,
                                   const float* bias, float* ring,
                                   int channels, int kernel_size, int position,
                                   float* output) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    ring[static_cast<size_t>(channel) * kernel_size + (position % kernel_size)] = input[channel];
    float value = bias == nullptr ? 0.0f : bias[channel];
    for (int k = 0; k < kernel_size; ++k) {
        const int slot = (position - kernel_size + 1 + k + kernel_size) % kernel_size;
        value += weight[static_cast<size_t>(channel) * kernel_size + k] *
                 ring[static_cast<size_t>(channel) * kernel_size + slot];
    }
    output[channel] = value / (1.0f + expf(-value));
}

void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, hipStream_t stream) {
    u4a16_g32_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
        qw, scales, mins, x, y, rows, cols);
}
void launch_w8a16_dequant(const int8_t* w, const float* scale, hip_bfloat16* out,
                          size_t count, int cols, hipStream_t stream) {
    w8a16_dequant_kernel<<<dim3(static_cast<unsigned int>((count + 255) / 256)), dim3(256), 0, stream>>>(w, scale, out, count, cols);
}
void launch_tied_vocab_gemv(const hip_bfloat16* weight, const hip_bfloat16* x,
                            float* logits, int rows, int cols, hipStream_t stream) {
    tied_vocab_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(weight, x, logits, rows, cols);
}
void launch_argmax(const float* values, int* result, int count, hipStream_t stream) {
    argmax_kernel<<<dim3(1), dim3(256), 0, stream>>>(values, result, count);
}
void launch_gdn_parameters(const float* a, const float* b, const float* a_log,
                           const float* dt_bias, float* g, float* beta,
                           int count, hipStream_t stream) {
    gdn_parameter_kernel<<<dim3((count + 255) / 256), dim3(256), 0, stream>>>(
        a, b, a_log, dt_bias, g, beta, count);
}
void launch_conv1d_silu(const float* input, const float* weight, const float* bias,
                        float* ring, int channels, int kernel_size, int position,
                        float* output, hipStream_t stream) {
    conv1d_silu_kernel<<<dim3((channels + 255) / 256), dim3(256), 0, stream>>>(
        input, weight, bias, ring, channels, kernel_size, position, output);
}

}  // namespace halo_lm_ops
