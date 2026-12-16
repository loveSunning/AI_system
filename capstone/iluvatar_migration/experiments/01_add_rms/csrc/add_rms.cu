#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstddef>

namespace {
constexpr int kHidden = 4096;
constexpr int kThreads = 256;
constexpr int kItems = kHidden / kThreads;
constexpr float kEpsilon = 1.0e-6f;

// One block owns one token. Keep the unrounded sum for the normalization.
__global__ void add_rms_fp16_4096(__half* __restrict__ x, __half* __restrict__ residual,
                                  const __half* __restrict__ weight) {
    const int tid = threadIdx.x;
    const size_t row = static_cast<size_t>(blockIdx.x) * kHidden;
    float values[kItems];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const size_t pos = row + tid + i * kThreads;
        const float value = __half2float(x[pos]) + __half2float(residual[pos]);
        values[i] = value;
        residual[pos] = __float2half_rn(value);
        sum += value * value;
    }

    // Avoid assumptions about warp size or shuffle masks on the two targets.
    __shared__ float partial[kThreads];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / kHidden + kEpsilon);
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int col = tid + i * kThreads;
        x[row + col] = __float2half_rn(values[i] * scale * __half2float(weight[col]));
    }
}
}  // namespace

#ifdef _WIN32
#define ILU_EXPORT __declspec(dllexport)
#else
#define ILU_EXPORT __attribute__((visibility("default")))
#endif

// The adapter checks layout, device, dtype and disjoint storage before launch.
extern "C" ILU_EXPORT int ilu_add_rms_fp16_4096(__half* x, __half* residual,
                                                const __half* weight, int rows,
                                                cudaStream_t stream) {
    if (!x || !residual || !weight || rows <= 0) return cudaErrorInvalidValue;
    add_rms_fp16_4096<<<rows, kThreads, 0, stream>>>(x, residual, weight);
    return cudaGetLastError();
}
