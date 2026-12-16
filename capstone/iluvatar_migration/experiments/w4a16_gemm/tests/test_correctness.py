import argparse
from pathlib import Path

import torch

from .inputs import inputs


@torch.inference_mode()
def check():
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    op = torch.ops.ilu_learning.w4a16_gemm
    for m, k, n, group in [
        (0, 32, 8, 32), (1, 128, 137, 32), (4, 256, 128, 64),
        (5, 128, 7, 128), (16, 128, 64, 32), (17, 384, 72, 128),
        (65, 512, 256, 64), (128, 4096, 512, 128),
    ]:
        x, q, scales, w = inputs(m, k, n, group)
        result = op(x, q, scales, group)
        expected = (x.float() @ w.float()).half()
        torch.testing.assert_close(result, expected, atol=0.002, rtol=0.002)
        error = (result - expected).abs().max().item() if m else 0
        print(f"M={m} K={k} N={n} G={group} max_abs={error:.6g}")

    # One-hot rows verify all eight nibble positions, including the sign bit.
    x = torch.eye(32, dtype=torch.float16, device="cuda")
    q = torch.full((4, 1), -19088744, dtype=torch.int32, device="cuda")  # 0xfedcba98
    s = torch.ones(1, 1, dtype=torch.float16, device="cuda")
    expected = torch.arange(8, device="cuda").repeat(4).half()
    torch.testing.assert_close(op(x, q, s, 32).flatten(), expected, rtol=0, atol=0)

    for args, reason in [
        ((x.float(), q, s, 32), "expected FP16"),
        ((x, q.half(), s, 32), "expected FP16"),
        ((x.t(), q, s, 32), "contiguous"),
        ((x, q, s, 0), "group size"),
        ((x, q[:-1], s, 32), "packed shape"),
        ((x, q, s[:, :0], 32), "packed shape"),
        ((x, q.cpu(), s, 32), "same CUDA device"),
    ]:
        try:
            op(*args)
        except RuntimeError as exc:
            if reason not in str(exc):
                raise
        else:
            raise AssertionError(f"missing validation: {reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    torch.ops.load_library(str(parser.parse_args().library.resolve(strict=True)))
    with torch.cuda.stream(torch.cuda.Stream()):
        check()
    torch.cuda.synchronize()
    print("PASS W4A16")
