#include "launch.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#ifdef ILU_USE_WMMA
#include <mma.h>
#endif

namespace {
__device__ __forceinline__ __half dequant(unsigned word, int i, float scale) {
    const int value = static_cast<int>((word >> (4 * i)) & 15u) - 8;
    return __float2half_rn(value * scale);
}

// Each thread reads adjacent columns with its neighbours. No warp-size assumptions.
__global__ void packed_dot(const __half* x, const int32_t* q, const __half* scales,
                           __half* y, int n, int k, int group, int tiles) {
    const int row = blockIdx.x / tiles;
    const int col = (blockIdx.x % tiles) * blockDim.x + threadIdx.x;
    if (col >= n) return;
    float acc = 0;
    for (int base = 0; base < k; base += group) {
        const float scale = __half2float(scales[size_t(base / group) * n + col]);
        for (int p = base; p < base + group; p += 8) {
            const unsigned word = q[size_t(p / 8) * n + col];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += __half2float(x[size_t(row) * k + p + i]) *
                       __half2float(dequant(word, i, scale));
            }
        }
    }
    y[size_t(row) * n + col] = __float2half_rn(acc);
}

#ifdef ILU_USE_WMMA
// Four warps share A and compute adjacent 16x16 output tiles. Zero-pad M/N tails.
__global__ void packed_mma(const __half* x, const int32_t* q, const __half* scales,
                           __half* y, int m, int n, int k, int group, int tiles) {
    using namespace nvcuda;
    __shared__ __align__(32) __half a[16][16], b[16][64];
    __shared__ __align__(32) float out[16][64];
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int r = (blockIdx.x / tiles) * 16;
    const int c = (blockIdx.x % tiles) * 64;
    const int col = c + tid % 64;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);
    for (int p = 0; p < k; p += 16) {
        for (int i = tid; i < 256; i += 128) {
            const int row = r + i / 16;
            a[i / 16][i % 16] = row < m ? x[size_t(row) * k + p + i % 16]
                                         : __float2half(0.f);
        }
        const int half_tile = tid / 64;
        const unsigned word = col < n ? q[size_t(p / 8 + half_tile) * n + col] : 0;
        const float scale = col < n ? __half2float(scales[size_t(p / group) * n + col]) : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            b[half_tile * 8 + i][tid % 64] = dequant(word, i, scale);
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
        wmma::load_matrix_sync(af, &a[0][0], 16);
        wmma::load_matrix_sync(bf, &b[0][warp * 16], 64);
        wmma::mma_sync(acc, af, bf, acc);
        __syncthreads();
    }
    wmma::store_matrix_sync(&out[0][warp * 16], acc, 64, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid / 64; i < 16; i += 2)
        if (r + i < m && col < n)
            y[size_t(r + i) * n + col] = __float2half_rn(out[i][tid % 64]);
}
#endif
}  // namespace

cudaError_t launch_w4a16(const void* x, const int32_t* q, const void* scales, void* y,
                         int m, int n, int k, int group, cudaStream_t stream) {
    auto a = static_cast<const __half*>(x);
    auto s = static_cast<const __half*>(scales);
    auto out = static_cast<__half*>(y);
#ifdef ILU_USE_WMMA
    if (m > 4) {
        const int tiles = (n + 63) / 64;
        packed_mma<<<((m - 1) / 16 + 1) * tiles, 128, 0, stream>>>(
            a, q, s, out, m, n, k, group, tiles);
        return cudaGetLastError();
    }
#endif
    const int tiles = (n + 127) / 128;
    packed_dot<<<m * tiles, 128, 0, stream>>>(a, q, s, out, n, k, group, tiles);
    return cudaGetLastError();
}
