#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

cudaError_t launch_w4a16(const void* x, const int32_t* q, const void* scales, void* y,
                         int m, int n, int k, int group, cudaStream_t stream);
