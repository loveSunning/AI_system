import argparse
import statistics
from pathlib import Path

import torch

from .inputs import inputs


def measure(fn):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(20):
        fn()
    times = []
    for _ in range(3):
        start.record()
        for _ in range(100):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 100)
    return statistics.median(times)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--group", type=int, choices=(32, 64, 128), default=128)
    args = parser.parse_args()
    if args.k <= 0 or args.k % args.group or args.n <= 0:
        parser.error("K must contain complete groups and N must be positive")
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__)
    print(f"K={args.k} N={args.n} G={args.group}, us/call, median of 3 x 100")
    op = torch.ops.ilu_learning.w4a16_gemm
    for m in (1, 4, 16, 128):
        x, q, s, w = inputs(m, args.k, args.n, args.group)
        torch.testing.assert_close(op(x, q, s, args.group), (x.float() @ w.float()).half(),
                                   atol=0.002, rtol=0.002)
        packed = measure(lambda: op(x, q, s, args.group))
        dense = measure(lambda: x @ w)
        print(f"M={m:3d} W4A16={packed:.2f} dense_fp16={dense:.2f}")


if __name__ == "__main__":
    main()
