"""Exercise vLLM 0.31.0's real GPTQ method and selector in a disposable process."""
import argparse
import os
from dataclasses import replace
from unittest.mock import patch

import torch

from .inputs import inputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iluvatar", action="store_true")
    args = parser.parse_args()
    if os.getenv("AI_SYSTEM_ILU_OP") != "w4a16":
        parser.error("set AI_SYSTEM_ILU_OP=w4a16 and AI_SYSTEM_W4A16_LIBRARY")
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm.model_executor.kernels import linear
    from vllm.platforms import current_platform

    from ilu_w4a16_plugin.kernel import MyW4A16LinearKernel
    from ilu_w4a16_plugin.registration import register

    if args.iluvatar:
        from vllm_iluvatar.model_executor.layers.quantization.backends.gptq.linear import (
            IluAutoGPTQLinearMethod as Method,
        )
        from vllm_iluvatar.model_executor.layers.quantization.configs.gptq import (
            IluAutoGPTQConfig as Config,
        )
    else:
        from vllm.model_executor.layers.quantization.auto_gptq import (
            AutoGPTQConfig as Config,
            AutoGPTQLinearMethod as Method,
        )

    platform = current_platform._enum
    table = linear._POSSIBLE_KERNELS
    assert MyW4A16LinearKernel in table[platform], "check entry point and VLLM_PLUGINS"
    register()
    assert table[platform].count(MyW4A16LinearKernel) == 1
    print("registered:", [cls.__name__ for cls in table[platform]])

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = Config(weight_bits=4, group_size=128, desc_act=False, is_sym=True,
                    lm_head_quantized=False, dynamic={}, full_config={})
    method, layer = Method(config), torch.nn.Module()
    k, n = 512, 256
    # Isolate the candidate only in this test. Keep the selector and all checks.
    with patch.dict(table, {platform: [MyW4A16LinearKernel]}), torch.device("cuda"):
        method.create_weights(layer, k, [n], k, n, torch.float16)
    assert isinstance(method.kernel, MyW4A16LinearKernel), type(method.kernel)
    print("selected:", type(method).__name__, type(method.kernel).__name__)
    cfg = method.kernel.config
    for change in (dict(zero_points=True), dict(act_type=torch.bfloat16),
                   dict(group_size=-1), dict(partition_weight_shape=(k - 1, n))):
        assert not MyW4A16LinearKernel.can_implement(replace(cfg, **change))[0]

    x, q, s, w = inputs(18, k, n, 128)
    layer.qweight.copy_(q)
    layer.scales.copy_(s)
    layer.qzeros.fill_(0x77777777)
    method.process_weights_after_loading(layer)
    for x_in, bias in [(x[:1], None), (x.view(3, 6, k).transpose(0, 1), s[0])]:
        result = method.apply(layer, x_in, bias)
        expected = (x_in.float() @ w.float()).half()
        if bias is not None:
            expected += bias
        torch.testing.assert_close(result, expected, atol=0.002, rtol=0.002)
    print("PASS GPTQ method -> W4A16 -> torch.ops")


if __name__ == "__main__":
    main()
