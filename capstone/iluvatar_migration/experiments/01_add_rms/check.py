"""Check both in-place outputs on the active GPU, optionally against ixformer."""

import argparse
import os
from pathlib import Path

import torch

from ilu_add_rms import EPSILON, HIDDEN, try_add_rms


def reference(x, residual, weight):
    z = x.float() + residual.float()
    scale = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + EPSILON)
    return (z * scale * weight.float()).half(), z.half()


def compare(name, actual, expected, *, exact=False, tol=0.002):
    diff = (actual.float() - expected.float()).abs()
    relative = diff / expected.float().abs().clamp_min(1e-6)
    print(f"  {name}: max_abs={diff.max().item():.5g} max_rel={relative.max().item():.5g} "
          f"rmse={diff.square().mean().sqrt().item():.5g} "
          f"nan={actual.isnan().sum().item()} inf={actual.isinf().sum().item()}")
    if not actual.isfinite().all():
        raise AssertionError(f"nonfinite values in {name}")
    tol = 0 if exact else tol
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def check_fallback():
    x = torch.randn(2, HIDDEN, device="cuda", dtype=torch.float16)
    r, w = torch.randn_like(x), torch.randn_like(x[0])
    original = (x.clone(), r.clone(), w.clone())
    os.environ["AI_SYSTEM_ILU_OP"] = "off"
    assert try_add_rms(x, r, w, EPSILON) is None
    os.environ["AI_SYSTEM_ILU_OP"] = "add_rms"
    view = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)
    cases = [
        (x, r, w, EPSILON, HIDDEN), (x, r, w, 1e-5), (x, r, None, EPSILON),
        (x, x, w, EPSILON), (x, r, x[0], EPSILON),
        (view[:-1].view_as(x), view[1:].view_as(x), w, EPSILON),
        (x.t().contiguous().t(), r, w, EPSILON), (x, r[:1], w, EPSILON),
        (x[:0], r[:0], w, EPSILON), (x[:, :128], r[:, :128], w[:128], EPSILON),
        (x.float(), r.float(), w.float(), EPSILON), (x, r, w.float(), EPSILON),
        (x.cpu(), r.cpu(), w.cpu(), EPSILON),
    ]
    for args in cases:
        assert try_add_rms(*args) is None, "unsupported case reached the kernel"
    for actual, expected in zip((x, r, w), original):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(f"fallback: off + {len(cases)} unsupported cases passed")


def check_outputs(rows, case, vendor):
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.float16)
    r, w = torch.randn_like(x), torch.randn_like(x[0])
    if case == "zero":
        x.zero_()
        r.zero_()
    elif case == "tiny":
        x.mul_(1e-5)
        r.mul_(1e-5)
    elif case == "large":
        x.mul_(1024)
        r.mul_(1024)
        x[0, 0] = 30000
        r[0, 0] = 30000

    expected = reference(x, r, w)
    a, b, weight = x.clone(), r.clone(), w.clone()
    print(f"T={rows} {case}")
    out, residual = try_add_rms(a, b, weight, EPSILON)
    assert out is a and residual is b
    torch.testing.assert_close(weight, w, rtol=0, atol=0)
    compare("norm", out, expected[0])
    compare("residual", residual, expected[1], exact=True)
    if vendor:
        vx, vr = x.clone(), r.clone()
        vo, vs = vendor(vx, w, EPSILON, 1.0, vr)
        print(f"  ixformer aliases: x={vo.data_ptr() == vx.data_ptr()} "
              f"residual={vs.data_ptr() == vr.data_ptr()}")
        compare("ixformer norm vs reference", vo, expected[0], tol=0.01)
        compare("ixformer residual vs reference", vs, expected[1], tol=0.01)
        compare("norm vs ixformer", out, vo, tol=0.01)
        compare("residual vs ixformer", residual, vs, tol=0.01)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--ixformer", action="store_true", help="also check the vendor implementation")
    args = parser.parse_args()
    os.environ["AI_SYSTEM_ILU_LIBRARY"] = str(args.library.resolve(strict=True))
    vendor = None
    if args.ixformer:
        from ixformer.inference.functions import fused_add_rms_norm
        vendor = fused_add_rms_norm
    print(f"GPU={torch.cuda.get_device_name()} torch={torch.__version__} library={args.library}")
    torch.manual_seed(42)
    with torch.cuda.stream(torch.cuda.Stream()):
        check_fallback()
        for rows in (1, 2, 7, 16, 128, 512, 2048):
            check_outputs(rows, "random", vendor)
        for case in ("zero", "tiny", "large"):
            check_outputs(7, case, vendor)
    torch.cuda.synchronize()
    print("PASS")


if __name__ == "__main__":
    main()
