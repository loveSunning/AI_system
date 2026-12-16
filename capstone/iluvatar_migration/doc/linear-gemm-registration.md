# vLLM Linear 的三种接入方式与 W4A16 GEMM

[返回案例 7](../README.md) · [可运行实验](../experiments/w4a16_gemm/README.md) · [天数插件架构](plugin-architecture.md) · [精度选型](precision-support.md)

以下按 **vLLM v0.31.0 和 vllm-iluvatar v0.31.0** 对读。先看一个容易混淆的问题。

## 1. 第一种究竟注册到哪里？

```python
from vllm.model_executor.kernels.linear import register_linear_kernel
from vllm.platforms import current_platform

register_linear_kernel(
    MyW4A16LinearKernel,
    platform=current_platform._enum,
    kernel_type="mp",
)
```

**注册到 MP 这张候选表中指定平台的有序列表。** 先由 `kernel_type` 选表，再由 `platform` 选列表，最后追加一个 Python 类。不会注册新平台，不会写进某个 Method 的私有列表，也不会生成 Backend 名称。

```text
kernel_type          表                             平台键 → 有序候选
"mp"                 _POSSIBLE_KERNELS              CUDA  → [CutlassW4A8, Machete, Marlin, …, MyW4A16]
                                                     ROCM  → [RDNA3W4A16, …]
"int8"               _POSSIBLE_INT8_KERNELS          CUDA  → […]
"fp8"                _POSSIBLE_FP8_KERNELS           CUDA  → […]

单独的 Backend 映射  _LINEAR_BACKEND_KERNEL_MAP      "marlin" → {多个类型的实现类, …}
```

图中省略类名后缀。对 `mp` 而言，[注册函数](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/kernels/linear/__init__.py#L1195-L1240)等价于 `_POSSIBLE_KERNELS.setdefault(platform, []).append(kernel_class)`。这里的键是 **PlatformEnum**，没有使用显卡型号、`ivcore11`、GPTQ 或 `"marlin"`。同一平台下，任何调用 MP 选择器的 Method 都可能看到这个类。直接调用固定算子的 Method 看不到它。注册只对当前 Python 进程有效，重复调用还会重复追加。

### 哪一层决定什么？

| 问题 | 负责的对象 | W4A16 例子 |
|---|---|---|
| 在哪种平台运行？ | Platform | 当前运行时的 `current_platform._enum` |
| 这个 checkpoint 的这一层如何加载和执行？ | QuantizationConfig → LinearMethod | `AutoGPTQConfig.get_quant_method` 选出 `AutoGPTQLinearMethod` |
| 给哪类算子选实现？ | Method 调用的 Selector | GPTQ 的 `choose_mp_linear_kernel` 查 MP，MP 指 mixed precision |
| 指定计算实现家族时如何缩小范围？ | 上游 Backend 映射与筛选 | `marlin`、`cutlass` 各对应一组类。一个家族可横跨多张表 |
| 谁检查布局、做 repack、处理 bias？ | LinearKernel 封装类 | `MyW4A16LinearKernel` |
| Python 调用如何到达设备代码？ | PyTorch Dispatcher → C++ launcher → GPU kernel | `torch.ops.ilu_learning.w4a16_gemm` → `packed_dot` 或 `packed_mma` |

这几项不是逐层嵌套的注册表。例如，[AutoGPTQLinearMethod](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/layers/quantization/auto_gptq.py#L321-L447) 在 `create_weights` 里根据本地分片的 K、N、类型和组大小选类并实例化。权重加载完成后再调用 `process_weights_after_loading`，每次推理用已保存实例的 `apply_weights`。已经创建的层不会因后来注册而重新选择。运行时的 M 可以在 C++ launcher 里继续分流。

### 注册后为什么可能一次都没执行？

按 v0.31.0 [MP 选择器](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/kernels/linear/__init__.py#L813-L880)和 [Backend 解析](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/kernels/linear/__init__.py#L235-L400)顺序检查。

1. 从当前平台读取 [MP 列表](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/kernels/linear/__init__.py#L500-L525)。插件必须在目标 worker 建层前加载。
2. 先查 `mixed_precision` 的按类型覆盖，再查全局 `linear_backend`。`auto` 保留原顺序。显式指定时，按 Backend 集合筛选，交集为空则发出警告并使用原列表。若交集非空但其中的类全部不兼容，后面会报错，不会再遍历被过滤掉的类。
3. 顺次跳过 `VLLM_DISABLED_KERNELS` 中的类名和设备能力不足的类，检查 `can_implement(config)`。首个通过的类胜出，不会现场跑 benchmark。全部失败则带原因报错。
4. 例如，Marlin 和自研实现都可用，Marlin 排在前面时就会先返回。仅禁用 Marlin 仍可能命中别的候选。新增 `--linear-backend my_w4a16` 还要接入配置允许值、映射或厂商选择逻辑，调用注册函数不会自动完成这些工作。

调试时先打印候选表，再看 Method 记录的类名，最后用 GPU 轨迹确认算子执行。实验中的 [smoke_vllm.py](../experiments/w4a16_gemm/tests/smoke_vllm.py) 只在测试进程临时隔离候选，退出作用域即恢复。私有表不宜作为线上优先级接口。[上游 main](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/__init__.py) 仍需按实际提交核对，尤其是支持性检查和候选排序。

## 2. 三种方式怎么选？

| 方式 | 登记的内容 | 谁消费它 | 适用改动 |
|---|---|---|---|
| ① 注册 LinearKernel | `register_linear_kernel` 追加实现类 | 既有 Selector | 沿用原量化语义与加载过程，换 GEMM 实现 |
| ② 注册量化配置、选择 Method | `register_quantization_config` 建立量化名 → Config 类的映射 | Config 的 `get_quant_method(layer, prefix)` 返回 Method 实例 | 改 checkpoint 解析、权重量化、激活量化或整个计算流程 |
| ③ 接入 PyTorch Operator | `TORCH_LIBRARY` 声明 schema，`TORCH_LIBRARY_IMPL` 关联设备实现 | `torch.ops` 与 Dispatcher | 提供独立的 C++/CUDA/CoreX 算子，也可在原 launcher 内更换实现 |

**① 只换计算实现。** 在 [MPLinearKernel 接口](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py)中实现支持性检查、加载后转换和前向。原 Method 必须调用对应 Selector，并且能交出所需的参数。若仅需改变打包排列，优先在加载后做一次 repack。不要把已经按 Marlin 重排的权重当成原生 GPTQ 数据。

**② 改变量化流程。** [装饰器](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/layers/quantization/__init__.py)注册的是 Config 类。已有 Config 也可以直接改自己返回的 Method，不必为每个 Method 新建一个全局名字。以下仅示意分派，省略具体的配置解析与数值实现。

```python
@register_quantization_config("my_fp8_to_int8")
class MyConfig(Fp8Config):
    @classmethod
    def get_name(cls):
        return "my_fp8_to_int8"

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase) and should_convert(layer, prefix):
            return MyLinearMethod(self)
        return super().get_quant_method(layer, prefix)
```

例如 FP8 → W8A8 时，`create_weights` 建立参数与分片信息，`process_weights_after_loading` 完成反量化、重定标和 INT8 打包，`apply` 动态量化激活并处理输出缩放。只有实现这些契约并让配置与模型匹配后，才有意义指定新的 `--quantization` 名称。新 Method 仍可复用选择器和已有算子。

**③ 换底层算子。** [PyTorch 自定义算子接口](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)有两种常用接法。

- 新算子使用独立命名空间，编译 [binding.cpp](../experiments/w4a16_gemm/csrc/binding.cpp)，再用 `torch.ops.load_library(path)` 加载。在已有封装中改调用点，或与①组合新增封装。只加载库不会改动 vLLM 的选择结果。
- 若原 schema、权重布局、流、别名和输出语义全部兼容，可改原 C++ launcher 并重编译，按 M 分流或整段替换。上层接口可保持不变。不要靠另一个动态库重复声明同名 schema 或覆盖相同 dispatch key。图模式还要检查 Fake/Meta、捕图和重放。

## 3. 天数 v0.31.0 的实际入口

| 路径 | 追踪位置 | 对方式①的影响 |
|---|---|---|
| GPTQ | [Config](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/configs/gptq.py#L65-L94) → [IluAutoGPTQLinearMethod](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/backends/gptq/linear.py#L38-L164) → [厂商 MP 选择器](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/kernels/linear/__init__.py) | 先经过 Method 自身的 Marlin 支持检查。厂商选择器读取非空的 `VLLM_ILU_LINEAR_BACKEND`，否则查配置。值为 `gptq_marlin` 时直接验证并返回厂商类，失败就报错。其余情况委托上游，才会读取我们追加的候选 |
| AWQ | [IluAWQMarlinLinearMethod.apply](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/backends/awq/linear.py#L108-L132) | 该分支直接调用 `ops.awq_gemm`。仅注册 MP 类不会改变它 |
| FP8 或精度转换 | [FP8 Method](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/backends/fp8/linear.py) · [量化注册入口](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/_registration.py) | 先核对实际选中的 Method 与转换策略。目录名 `backends/` 不表示里面的每个类都在上游 Backend 映射中 |

厂商选择器的注释称社区没有 MP 注册点，但配套上游 v0.31.0 中已经有注册函数。**以实际导入文件和可达分支为准。** `VLLM_ILU_LINEAR_BACKEND=my_w4a16` 在这一版本没有对应的自研分支。若要在厂商端强制选择，可在开发副本为它显式加分支、验证兼容性并设计失败策略。本实验保持厂商源码不变。

## 4. 自研高性能 GEMM 的推荐接法

先组合 **① + ③**，保留原 Method 对 checkpoint、张量并行分片和量化参数的管理。以下是独立工程建议，文件按所需功能添加。

```text
my_vllm_plugin/
├── csrc/
│   ├── binding.cpp          # TORCH_LIBRARY 与设备实现注册
│   ├── w4a16_gemm.cu        # GEMM 和 launcher
│   └── w4a16_repack.cu      # 可选，加载后一次性改变布局
├── kernels/
│   └── my_w4a16.py          # LinearKernel 封装
├── quantization/            # 需要方式②时再加
│   ├── config.py
│   └── method.py
├── registration.py          # worker 初始化时加载库并登记候选
├── tests/
│   ├── test_correctness.py
│   └── benchmark_gemm.py
└── pyproject.toml
```

理想调用链中有两段时间顺序，选择发生在建层时。

```text
建层    原始 vLLM GPTQ Method → 原始 Kernel Selector → MyW4A16LinearKernel
加载    Method.process_weights_after_loading → Kernel 校验布局 / 可选 repack
推理    Method.apply → MyW4A16LinearKernel.apply_weights
                     → torch.ops.my_ops.w4a16_gemm
                     → My CUDA GEMM → Tensor Core MMA
```

[仓库案例](../experiments/w4a16_gemm/README.md)将封装和注册集中在 `ilu_w4a16_plugin/`，用 `ilu_learning` 命名空间，直接消费 K 维打包权重，无需另写 repack。NVIDIA 的大 M 路径用 WMMA，CoreX 路径先验证可移植的解包与点积。后续可在 launcher 后面接 CUTLASS/CuTe 分块内核，分别测小 M 的权重带宽和大 M 的计算吞吐。若进一步研究 W4A8、动态激活量化或 FP8 转 INT8，再评估方式②。
