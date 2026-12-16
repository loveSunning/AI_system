import os
from functools import lru_cache
from pathlib import Path


def register():
    """Invoked by vllm.general_plugins in each process, before layer construction."""
    if os.getenv("AI_SYSTEM_ILU_OP") == "w4a16":
        _register_once()


@lru_cache(maxsize=1)
def _register_once():
    import torch
    from vllm.model_executor.kernels.linear import register_linear_kernel
    from vllm.platforms import current_platform

    from .kernel import MyW4A16LinearKernel

    if current_platform.device_type != "cuda":
        raise RuntimeError("Expected a CUDA-compatible PyTorch platform")
    path = os.environ["AI_SYSTEM_W4A16_LIBRARY"]
    torch.ops.load_library(str(Path(path).resolve(strict=True)))
    register_linear_kernel(MyW4A16LinearKernel, platform=current_platform._enum, kernel_type="mp")
