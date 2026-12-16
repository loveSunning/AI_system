"""Eager inference adapter for the vllm-iluvatar fused_add_rms_norm provider."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

import torch

HIDDEN = 4096
EPSILON = 1e-6


@lru_cache(maxsize=1)
def _launcher():
    path = os.environ.get("AI_SYSTEM_ILU_LIBRARY")
    if not path:
        raise RuntimeError("Set AI_SYSTEM_ILU_LIBRARY to the built add_rms library")
    launch = ct.CDLL(str(Path(path).resolve(strict=True))).ilu_add_rms_fp16_4096
    launch.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    launch.restype = ct.c_int
    return launch


def try_add_rms(x, x_residual, weight, epsilon, variance_size=None):
    """Return None before any writes if the original provider should handle this call."""
    if os.environ.get("AI_SYSTEM_ILU_OP", "off") != "add_rms":
        return None
    if torch.compiler.is_compiling() or variance_size is not None or epsilon != EPSILON:
        return None
    if weight is None or not x.is_cuda or x.ndim != 2 or x.shape[1] != HIDDEN:
        return None
    if not 0 < x.shape[0] <= 2**31 - 1 or x_residual.shape != x.shape or weight.shape != (HIDDEN,):
        return None

    tensors = (x, x_residual, weight)
    if any(t.device != x.device or t.dtype != torch.float16 or not t.is_contiguous()
           or t.is_neg() or (torch.is_grad_enabled() and t.requires_grad) for t in tensors):
        return None

    # Contiguous slices of the same allocation can overlap despite different pointers.
    pointers = [t.data_ptr() for t in tensors]
    spans = sorted((p, p + t.numel() * t.element_size()) for p, t in zip(pointers, tensors))
    if not spans[0][0] or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return None

    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream()
        status = _launcher()(*pointers, x.shape[0], stream.cuda_stream)
        if status:
            # Never retry after an in-place launch. It may already have modified x.
            raise RuntimeError(f"ilu_add_rms_fp16_4096 launch failed with status {status}")
        for tensor in tensors:
            tensor.record_stream(stream)
        torch.autograd.graph.increment_version((x, x_residual))
    return x, x_residual
