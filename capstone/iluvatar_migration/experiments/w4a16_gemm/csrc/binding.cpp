#include "launch.h"

#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

namespace {
at::Tensor gemm(const at::Tensor& x, const at::Tensor& q, const at::Tensor& scales,
                int64_t group) {
    TORCH_CHECK(x.is_cuda() && x.device() == q.device() && x.device() == scales.device(),
                "expected all tensors on the same CUDA device");
    TORCH_CHECK(x.dim() == 2 && q.dim() == 2 && scales.dim() == 2 &&
                x.is_contiguous() && q.is_contiguous() && scales.is_contiguous() &&
                !x.is_neg() && !q.is_neg() && !scales.is_neg(), "expected contiguous matrices");
    TORCH_CHECK(x.scalar_type() == at::kHalf && q.scalar_type() == at::kInt &&
                scales.scalar_type() == at::kHalf, "expected FP16, int32, FP16");
    const auto m = x.size(0), k = x.size(1), n = q.size(1);
    TORCH_CHECK(group == 32 || group == 64 || group == 128, "unsupported group size");
    TORCH_CHECK(k > 0 && k % group == 0 && n > 0 && q.size(0) == k / 8 &&
                scales.size(0) == k / group && scales.size(1) == n, "invalid packed shape");
    TORCH_CHECK(m <= INT32_MAX && n <= INT32_MAX - 127 && k <= INT32_MAX &&
                m * ((n + 63) / 64) <= INT32_MAX, "matrix exceeds launch limits");

    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty({m, n}, x.options());
    if (m != 0) {
        const auto status = launch_w4a16(x.data_ptr(), q.data_ptr<int32_t>(), scales.data_ptr(),
                                         out.data_ptr(), m, n, k, group,
                                         c10::cuda::getCurrentCUDAStream().stream());
        TORCH_CHECK(status == cudaSuccess, "w4a16_gemm: ", cudaGetErrorString(status));
    }
    return out;
}
}  // namespace

TORCH_LIBRARY(ilu_learning, m) {
    m.def("w4a16_gemm(Tensor x, Tensor qweight, Tensor scales, int group_size) -> Tensor");
}
TORCH_LIBRARY_IMPL(ilu_learning, CUDA, m) {
    m.impl("w4a16_gemm", &gemm);
}
