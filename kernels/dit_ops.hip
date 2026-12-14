#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace halo_dit_ops {
namespace {
__device__ __forceinline__ float f32(hip_bfloat16 x) { return static_cast<float>(x); }

__global__ void rmsnorm_kernel(const hip_bfloat16* x, const hip_bfloat16* weight,
                               hip_bfloat16* y, int rows, int width, int centered) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float sum[256];
    float acc = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = f32(x[static_cast<size_t>(row) * width + c]);
        acc += v * v;
    }
    sum[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (threadIdx.x < stride) sum[threadIdx.x] += sum[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sum[0] / static_cast<float>(width) + 1.0e-6f);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const size_t i = static_cast<size_t>(row) * width + c;
        const float scale = f32(weight[c]) + (centered ? 1.0f : 0.0f);
        y[i] = hip_bfloat16(f32(x[i]) * inv * scale);
    }
}

__global__ void swiglu_kernel(const hip_bfloat16* in, hip_bfloat16* out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = f32(in[2 * i]);
    const float u = f32(in[2 * i + 1]);
    out[i] = hip_bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void residual_kernel(hip_bfloat16* x, const hip_bfloat16* delta, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = hip_bfloat16(f32(x[i]) + f32(delta[i]));
}

__global__ void rope_qk_kernel(hip_bfloat16* q, hip_bfloat16* k,
                               int rows, int q_heads, int kv_heads, int dim,
                               float theta, int position_base) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= 32) return;
    const int lo = pair, hi = pair + 32;
    for (int row = 0; row < rows; ++row) {
        const float inv = powf(theta, -static_cast<float>(2 * pair) / 64.0f);
        const float angle = static_cast<float>(position_base + row) * inv;
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        for (int h = 0; h < q_heads; ++h) {
            hip_bfloat16* v = q + (static_cast<size_t>(row) * q_heads + h) * dim;
            const float a = f32(v[lo]), b = f32(v[hi]);
            v[lo] = hip_bfloat16(a * cs - b * sn);
            v[hi] = hip_bfloat16(a * sn + b * cs);
        }
        for (int h = 0; h < kv_heads; ++h) {
            hip_bfloat16* v = k + (static_cast<size_t>(row) * kv_heads + h) * dim;
            const float a = f32(v[lo]), b = f32(v[hi]);
            v[lo] = hip_bfloat16(a * cs - b * sn);
            v[hi] = hip_bfloat16(a * sn + b * cs);
        }
    }
}

// One block owns 64 columns of a single GDN head's FP32 matrix state (32 KiB LDS).
__global__ void gdn_scan_kernel(const float* q, const float* k, const float* v,
                                const float* decay, const float* beta,
                                float* y, int sequence, int heads) {
    extern __shared__ float state[];
    const int head = blockIdx.x / 2;
    const int tile = blockIdx.x & 1;
    const int col = tile * 64 + threadIdx.x;
    if (head >= heads || threadIdx.x >= 64) return;
    for (int i = threadIdx.x; i < 128 * 64; i += 64) state[i] = 0.0f;
    __syncthreads();
    for (int t = 0; t < sequence; ++t) {
        const size_t base = (static_cast<size_t>(t) * heads + head) * 128;
        float memory = 0.0f;
        for (int r = 0; r < 128; ++r) {
            const int ix = r * 64 + threadIdx.x;
            const float previous = state[ix] * decay[static_cast<size_t>(t) * heads + head];
            state[ix] = previous;
            memory += previous * k[base + r];
        }
        const float delta = (v[base + col] - memory) * beta[static_cast<size_t>(t) * heads + head];
        for (int r = 0; r < 128; ++r) {
            const int ix = r * 64 + threadIdx.x;
            state[ix] += k[base + r] * delta;
        }
        float value = 0.0f;
        for (int r = 0; r < 128; ++r) value += state[r * 64 + threadIdx.x] * q[base + r];
        y[base + col] = value;
    }
}

__global__ void refiner_kernel(const hip_bfloat16* query, const hip_bfloat16* keys,
                               const hip_bfloat16* values, float scale,
                               hip_bfloat16* output, int rows, int heads, int width) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (row >= rows || h >= heads || d >= width) return;
    __shared__ float scores[16];
    if (d == 0) {
        float maximum = -INFINITY;
        for (int j = 0; j < 16; ++j) {
            float score = 0.0f;
            for (int c = 0; c < width; ++c)
                score += f32(query[(static_cast<size_t>(row) * heads + h) * width + c]) *
                         f32(keys[(static_cast<size_t>(j) * heads + h) * width + c]);
            scores[j] = score / sqrtf(static_cast<float>(width));
            maximum = fmaxf(maximum, scores[j]);
        }
        float denom = 0.0f;
        for (int j = 0; j < 16; ++j) { scores[j] = expf(scores[j] - maximum); denom += scores[j]; }
        for (int j = 0; j < 16; ++j) scores[j] /= denom;
    }
    __syncthreads();
    float result = 0.0f;
    for (int j = 0; j < 16; ++j)
        result += scores[j] * f32(values[(static_cast<size_t>(j) * heads + h) * width + d]);
    output[(static_cast<size_t>(row) * heads + h) * width + d] =
        hip_bfloat16(f32(output[(static_cast<size_t>(row) * heads + h) * width + d]) + scale * result);
}
}  // namespace

void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight, hip_bfloat16* y,
                    int rows, int width, bool centered, hipStream_t stream) {
    rmsnorm_kernel<<<dim3(rows), dim3(256), 0, stream>>>(x, weight, y, rows, width, centered ? 1 : 0);
}
void launch_swiglu(const hip_bfloat16* in, hip_bfloat16* out, size_t count, hipStream_t stream) {
    swiglu_kernel<<<dim3(static_cast<unsigned int>((count + 255) / 256)), dim3(256), 0, stream>>>(in, out, count);
}
void launch_residual(hip_bfloat16* x, const hip_bfloat16* delta, size_t count, hipStream_t stream) {
    residual_kernel<<<dim3(static_cast<unsigned int>((count + 255) / 256)), dim3(256), 0, stream>>>(x, delta, count);
}
void launch_rope_qk(hip_bfloat16* q, hip_bfloat16* k, int rows, int q_heads,
                    int kv_heads, int dim, hipStream_t stream) {
    rope_qk_kernel<<<dim3(1), dim3(32), 0, stream>>>(q, k, rows, q_heads, kv_heads, dim, 10000000.0f, 0);
}
void launch_gdn_scan(const float* q, const float* k, const float* v,
                     const float* decay, const float* beta, float* y,
                     int sequence, int heads, hipStream_t stream) {
    gdn_scan_kernel<<<dim3(heads * 2), dim3(64), 32768, stream>>>(q, k, v, decay, beta, y, sequence, heads);
}
void launch_refiner(const hip_bfloat16* q, const hip_bfloat16* k,
                    const hip_bfloat16* v, float scale, hip_bfloat16* out,
                    int rows, int heads, int width, hipStream_t stream) {
    refiner_kernel<<<dim3(rows, heads), dim3(width), 0, stream>>>(q, k, v, scale, out, rows, heads, width);
}
}  // namespace halo_dit_ops
