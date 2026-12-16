import torch
from vllm.model_executor.kernels.linear import MPLinearKernel, MPLinearLayerConfig
from vllm.scalar_type import scalar_types


class MyW4A16LinearKernel(MPLinearKernel):
    @classmethod
    def get_min_capability(cls) -> int:
        # NVIDIA WMMA minimum. CoreX builds use the portable kernel.
        return 70

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        k, n = c.partition_weight_shape
        if c.weight_type != scalar_types.uint4b8 or c.zero_points:
            return False, "requires symmetric uint4b8"
        if c.act_type != torch.float16 or c.out_type not in (None, torch.float16):
            return False, "requires FP16 activations and output"
        if c.group_size not in (32, 64, 128) or k <= 0 or k % c.group_size or n <= 0 or n % 8:
            return False, "requires complete local K groups (32/64/128) and N divisible by 8"
        return True, None

    def process_weights_after_loading(self, layer):
        k, n = self.config.partition_weight_shape
        q, scales, _ = self._get_weight_params(layer)
        if (q.shape != (k // 8, n) or q.dtype != torch.int32
                or scales.shape != (k // self.config.group_size, n)
                or scales.dtype != torch.float16):
            raise ValueError("expected GPTQ [K/8,N] int32 and [K/group,N] FP16 scales")
        # Consume GPTQ's K-packed representation directly. Do not run Marlin repack.
        for name in (self.w_q_name, self.w_s_name):
            self._transform_param(layer, name, lambda param: param.contiguous())

    def apply_weights(self, layer, x, bias=None):
        k, n = self.config.partition_weight_shape
        if x.shape[-1] != k:
            raise ValueError(f"expected local K={k}, got {x.shape[-1]}")
        q, scales, _ = self._get_weight_params(layer)
        y = torch.ops.ilu_learning.w4a16_gemm(
            x.reshape(-1, k).contiguous(), q, scales, self.config.group_size
        )
        if bias is not None:
            y.add_(bias)
        return y.view(*x.shape[:-1], n)
