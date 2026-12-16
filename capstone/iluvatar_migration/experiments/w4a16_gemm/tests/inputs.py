import torch


def inputs(m, k, n, group):
    """Pack along K, low nibble first. The reference never unpacks qweight."""
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    values = torch.randint(-8, 8, (k, n), device="cuda", dtype=torch.int32)
    scales = (torch.rand(k // group, n, device="cuda") * 0.05 + 0.001).half()
    packed = torch.zeros(k // 8, n, device="cuda", dtype=torch.int32)
    for i in range(8):
        packed.bitwise_or_((values[i::8] + 8) << (4 * i))
    weight = (values.float() * scales.float().repeat_interleave(group, dim=0)).half()
    return x, packed, scales, weight
