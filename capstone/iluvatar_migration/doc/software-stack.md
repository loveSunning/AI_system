# 天数智芯推理软件栈：从 vLLM 请求到 GPU 执行

[案例 7](../README.md) · [算子开发与接入](iluvatar-operators.md) · [三个目标模型的兼容性](model-compatibility.md)

**结论**　vLLM 决定这一轮处理哪些 token，模型代码决定执行哪些数学操作，天数插件把这些操作接到合适的实现。CoreX PyTorch 管理张量、设备和流，ixformer、原生扩展或 Triton 提供具体计算。CoreX 运行时和驱动将编译好的工作提交到 GPU。多卡通信与 KV 传输在需要交换数据时参与。编译器主要在构建、首次特化或预热时工作。

**适用范围**　2026-12-14 核对 [Deep-Spark/vllm-iluvatar 提交 329e8612](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/README.md)和 [vLLM 0.31.0 架构](https://docs.vllm.ai/en/v0.31.0/design/arch_overview/)。文中源码链接固定到这个插件版本。下层驱动与硬件按公开接口解释，未获得目标机动态库、指令或性能轨迹。本文聚焦在线推理，离线调用可跳过 HTTP 服务。

| 环境 | 配套关系 | 阅读方式 |
|---|---|---|
| 现有 AIagent 服务 | `script/corex-llvm` 记录 CoreX 4.4.0 和厂商 vLLM 0.11.2+corex.4.4.0 | 用本文理解职责分工。旧分支的类名、插件注册、算子路径和默认配置必须按实际镜像确认 |
| 本文分析的独立插件 | vLLM 0.31.x，CoreX 驱动与运行时 ≥5.0.0，CoreX PyTorch ≥2.10.0，ixformer ≥0.7.0，配套 Triton | [发布环境](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/release/0.31.0/index.md)为 CoreX 5.0.1、Python 3.12、Ubuntu 24.04、x86_64。不要在旧服务上直接覆盖安装 |

## 1. 先看全图

实线表示典型运行调用或数据依赖，虚线表示准备与可选路径。一个请求可以在不同层分别命中库算子、预编译扩展和 Triton。

```mermaid
flowchart TD
    A["客户端"] --> B["vLLM API Server · 模板、分词、流式输出"]
    B <-->|ZMQ| C["EngineCore · 调度器与 KV 管理"]
    C --> D["Executor → GPU Worker → Model Runner"]
    D --> E["模型层 · Attention / GDN / MoE / LM Head"]
    E --> F["vLLM IR、后端选择与 PyTorch 分发"]
    P["vllm-iluvatar · 平台、模型与算子注册"] -.-> D
    P -.-> F
    F --> G["ixformer · 模型专用算子和矩阵计算后端"]
    F --> H["插件 _C.so · 自带内核或库包装"]
    F --> I["PyTorch 原生运算或 Triton 内核"]
    H -->|部分算子| G
    J["CoreX Clang / CMake · 构建扩展"] -.-> H
    K["可选图编译 / Triton JIT"] -.-> I
    G --> R["CoreX 运行时 · 流、事件、内存与启动"]
    H --> R
    I --> R
    R --> S["用户态驱动接口 → 宿主机内核驱动"]
    S --> T["天数 GPU · 计算单元、缓存、显存"]
    E -.-> U["并行通信 · torch.distributed / ixformer.distributed"]
    U -.-> R
    D -.-> V["可选 KV 连接器 · NIXL / Mooncake"]
```

**从图中分清三件事**

- **调度**决定哪些请求、token 和缓存块参与这一步。在 CPU 上等待调度时，优化矩阵乘法无法直接消除这段排队。
- **分发**决定某个数学操作由哪个实现完成。模型调用 RMSNorm，不足以确定设备端的 kernel 名。
- **提交与执行**把操作排入设备流并处理依赖。CPU 函数返回时 GPU 可能仍在执行。测量要覆盖完成时刻。

## 2. 一条聊天请求如何往返

| 阶段 | 软件和所在位置 | 输入、职责与交给下一步的结果 |
|---|---|---|
| ① 接收 | vLLM OpenAI 兼容 API Server，CPU | 检查模型名和参数，套用聊天模板。Tokenizer 将文本转成 token ID；多模态处理器按需准备图像等输入。Transformers 常提供配置、分词器和处理器，模型前向可由 vLLM 自己实现 |
| ② 入队 | AsyncLLM / EngineCoreClient，CPU | 给请求分配标识并异步收发。典型 V1 多进程模式用 ZeroMQ 在 API 端与 EngineCore 间传消息。这里的通信与 GPU 集合通信分开 |
| ③ 调度 | EngineCore、Scheduler、KV Cache Manager，CPU | 根据 token 预算、可用缓存、运行中请求与前缀命中情况，决定各请求本轮推进多少 token、分配哪些逻辑块，产生 SchedulerOutput |
| ④ 分发任务 | Executor、Worker，CPU 控制每个设备 | Executor 协调一个或多个 worker。天数 [IluWorker](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/v1/worker/gpu_worker.py)处理设备初始化、可用显存估算、预热、量化缓存和空闲 DP rank 等情况 |
| ⑤ 准备批次 | [IluvatarGPUModelRunner](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/v1/worker/gpu/model_runner.py#L475)，CPU 与 GPU | 更新请求、构造位置和槽位映射、准备 block table 与 Attention 元数据，管理设备端 KV 张量及量化 scale。Runner V2 是执行器实现版本，vLLM V1 是引擎架构，两者可同时出现 |
| ⑥ 前向 | vLLM 模型、后端与 PyTorch，GPU 为主 | Embedding → 多个 Decoder Layer → 最终归一化 → LM Head。层内按模型走 Attention、GDN、Dense 或 MoE，按需触发跨卡通信 |
| ⑦ 选 token | Sampler、[天数 TopK/TopP 适配](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/v1/sample/ops/topk_topp_sampler.py) | 按生成参数对 logits 取最大值或采样，必要时应用约束和投机验证。词表采样、MoE 专家选择和稀疏注意力索引是三种不同的 TopK |
| ⑧ 返回与继续 | EngineCore、输出处理器、API Server | 更新进度、检查终止条件，未完成的请求重新参与调度。输出 token 经增量解码后流式返回，结束或取消后释放可回收的缓存资源 |

上游入口可沿 [AsyncLLM](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/engine/async_llm.py) → [EngineCore](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/engine/core.py) → [Scheduler](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/core/sched/scheduler.py) → [KV 管理器](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/core/kv_cache_manager.py) 阅读。

### Prefill、Decode 和 Embedding 的差异

| 工作负载 | 设备上主要做什么 | 首先看什么 |
|---|---|---|
| Prefill | 并行处理提示词，生成 K/V 或递推状态，可能分块执行 | 首 token 延迟拆成排队、输入处理、前向和采样。再看大 GEMM、变长 Attention 和缓存写入 |
| Decode | 依据已有状态生成后续 token，通常每个活跃请求每步一个，投机解码等情况可不同 | 每步延迟、权重与 KV 读取、专家小矩阵、通信等待和启动间隔 |
| Embedding | 编码有效输入，按模型要求 pooling、归一化并输出向量 | 输入 token/s、条/s、P95 和向量误差。通常不进入自回归采样循环 |

现有项目的两张卡分别运行生成与 Embedding 服务。两个进程各用一张卡时，不发生这两个模型之间的 TP 归约或 EP 专家交换。要验证多卡通信，需要同一模型的多个 rank 参与。

## 3. 平台插件、PyTorch 和算子库各负责什么

### 服务启动时

1. **vLLM 插件发现**。安装包通过 [pyproject.toml](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/pyproject.toml#L14)暴露平台和通用入口。[register_platform 与 register_general](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/__init__.py#L117)分别负责平台接入及通用扩展。平台选择、模型注册、导入兼容与算子覆盖在这个阶段接好。
2. **IluPlatform**。基于 CUDA-like 接口提供设备能力、Attention backend、IR 实现优先级、通信器及配置检查。参见[平台实现](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/platforms/ilu_platform.py#L199)。`torch.cuda`、`CUDA` 分发键以及文件后缀 `.cu` 是兼容接口的线索，不能据此判断机器上运行的是 NVIDIA 二进制。
3. **模型加载器和量化方法**。根据 config 中的架构和量化信息选择模型类，读取权重分片，做名称映射、TP/EP 切分、合并、重排和 scale 准备。执行端必须使用与加载布局匹配的 GEMM。以 [DeepSeek-V4 权重加载](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/model.py#L27)为例，可追到专家精度选择和漏载校验。
4. **显存规划与预热**。Worker 估算权重、激活、工作区和图的峰值开销，供引擎规划可用缓存块。Runner 初始化各类缓存。调度器维护逻辑分配，PyTorch 分配设备张量，驱动参与底层显存映射。三者看到的“剩余空间”口径不同。

### 执行模型时

| 组件 | 职责与边界 | 可核对的入口 |
|---|---|---|
| vLLM 模型与 Attention Backend | 模型组织层间数据流；后端约定 KV 布局、元数据、Prefill 与 Decode 实现。GDN 等混合模型还要维护递推状态 | [GDN 层](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/mamba/gdn/ilu_qwen_gdn_linear_attn.py)、[V4 稀疏注意力](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/fp8_attention.py) |
| vLLM IR / CustomOp / OOT | IR 是框架定义的算子接口，按提供者优先级和参数条件选实现。CustomOp 可按平台选择类方法。OOT 允许插件在上游代码树外扩展类 | [IR 提供者](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/kernels/ilu_ops.py)、[RoPE 类覆盖](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/rotary_embedding/common.py#L28) |
| CoreX PyTorch、C10、ATen | Tensor 保存形状、步长、类型和设备。C10 等基础设施提供设备、流及分发支持，ATen 提供张量运算。dispatcher 按 schema 和分发键选择实现，既可运行基础运算也可调用扩展 | [PyTorch 自定义算子说明](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)、[插件绑定](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/torch_bindings.cpp) |
| vllm_iluvatar._C | 编译扩展，导入时注册一部分 `torch.ops._C` 入口。可以直接发射内核，也可以把参数转给 libixformer。Meta 实现仅用于推断形状等信息 | [C++ 绑定与设备实现](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/torch_bindings.cpp#L87) |
| ixformer | 天数推理算子和通信接口。Python 包装及共享库承担归一化、激活、Attention、路由、分组矩阵计算等。部分调用直接进入库，绕过插件的 `_C` | [插件 Python 包装](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/_custom_ops.py)、[C++ 转发](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/community/layernorm.cpp#L20) |
| IxMM、IxInfer | 插件和 ixformer 暴露的部分矩阵计算后端名称。根据芯片、权重布局、量化格式、输入形状与通信组合选择。没有证据表明每次 Linear 都经过二者 | [MoE 计算与权重布局](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/2-moe-compute-and-weight-layout.md)、[BF16 路径](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/bf16_moe_design.md) |
| Triton | 用 Python 描述块级并行、访存和归约。配套后端对特定类型与编译参数生成设备代码，常在预热或首次使用时编译并缓存 | [GDN gating 的 Triton 定义](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/mamba/gdn/ilu_qwen_gdn_linear_attn.py#L180)。存在定义不等于每轮调用 |

### 同一层为什么可能绕过自己写的内核

案例 7 计划替换 Residual Add + RMSNorm。先检查上游调用是否走 `ir.ops.fused_add_rms_norm`。若走该入口，[默认优先级](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/platforms/ilu_platform.py#L239)如下。

| 入口与条件 | 默认选择 | 对接入工作的影响 |
|---|---|---|
| RMSNorm，非 Inductor 默认路径 | iluvatar → vllm_c → native | 第一个实现直接调用 ixformer，第二个可经插件 C++ 再转给 ixformer |
| Fused Add RMSNorm，同上 | iluvatar → native | 该版本的插件没有注册同名 `torch.ops._C.fused_add_rms_norm`。只修改 C++ 兼容入口不会改变这个 IR 调用 |
| 启用 Inductor 且编译模式非 NONE | 默认 native | 允许图编译器进一步融合，最终时间线上可能找不到独立 Norm 内核 |

[iluvatar 提供者](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/kernels/ilu_ops.py#L25)还检查 variance_size 和权重 dtype。**案例 7 首先应在真实调用点记录一次提供者命中，再接入候选实现。** 若实际模型直接调用 `vllm._custom_ops` 或专用模型融合方法，需要追该分支。注册、加载、执行命中、性能收益是四项独立验证。

## 4. 从代码到硬件，区分构建与运行

### 4.1 三种产生或复用设备代码的方式

| 路径 | 何时发生 | 产物和作用 |
|---|---|---|
| C++ / .cu 预编译 | 构建插件或厂商库时 | setuptools 驱动 CMake，Ninja 执行构建任务。[编译器查找脚本](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/cmake/FindCOREXCOMPILER.cmake)定位 CoreX Clang/Clang++。[CMake 配置](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/CMakeLists.txt#L122)使用 `-x ivcore`，链接 PyTorch 与 ixformer，生成可导入的扩展。运行时加载已编译代码 |
| Triton JIT | 预热、首次遇到未缓存的特化条件时 | 编译块级程序，按需要选择配置。重复使用已缓存的内核。[插件预热辅助代码](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/warmup/jit_warmup_triton_helper.py)涉及 JIT 与调优缓存 |
| torch.compile / Inductor | 仅在配置启用且图可编译时 | TorchDynamo 捕获 Python 张量计算图，FX 表示图，Inductor 可融合或生成计算，也可保留外部库调用。[插件兼容补丁](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/ilu_patch/general_patches/patch_compilation_backends.py)处理接口和图重放差异 |

**LLVM 和图重放各做什么**　Clang 是编译前端，LLVM 提供中间表示及优化、目标代码生成基础设施。插件构建文件可以证明使用 CoreX Clang 和 ivcore 目标，无法据此推断每个厂商内核使用的 LLVM pass 或机器指令。vLLM IR 解决框架层选实现的问题，LLVM IR 服务于编译，两者处在不同阶段。

设备图捕获把兼容形状下的一串设备操作记下来，随后重放，减少 CPU 重复提交开销。它可以与已编译内核共同使用。关闭图重放后仍可能运行优化库和 JIT 内核。切换 eager、图模式或编译选项后，须重新核查输出、分派和峰值显存。

### 4.2 用真实 RoPE 内核追踪一次 GPU 提交

1. **接口**。模型走 `torch.ops._C.rotary_embedding` 时，PyTorch 根据设备键选择插件注册的 C++ 实现。另一条 `apply_rotary_emb` 接口有独立实现，两者的原地修改约定不同。
2. **提交**。[pos_encoding_kernels.cu](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/community/pos_encoding_kernels.cu#L259)取得 PyTorch 当前设备流。[发射宏](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/community/pos_encoding_kernels.cu#L172)指定 grid、block 和 stream。运行时负责按流提交操作，跨流依赖要通过事件或其它同步机制建立。
3. **驱动与设备**。CoreX 的 CUDA 兼容运行时为内核启动、内存、流与事件提供接口。用户态驱动库与宿主机内核驱动共同提供设备访问、上下文、地址映射和任务提交能力。驱动初始化和内存分配可以提前完成，不能把图中的箭头解释为每个 kernel 都有一次独立系统调用。
4. **计算**。[设备函数](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/community/pos_encoding_kernels.cu#L110)让一个线程块对应一个 token，线程分摊 Q/K 元素，读取位置与 sin/cos 缓存，旋转后写回。可从源码确认向量化与标量分支。矩阵乘法则通常还涉及分块、片上复用及矩阵计算单元，是否命中特定指令须检查目标架构的编译产物。
5. **消费结果**。后续 Attention 可以在有序的设备流上直接读取 Q/K，中间 Tensor 通常留在 GPU。需要主机读取或跨流消费时才建立相应完成条件。请求返回的文本由输出处理器解码，不需要把每层激活拷回 CPU。

### 4.3 哪些文件和工具属于哪一层

| 名称 | 作用 | 常见误判 |
|---|---|---|
| CoreX SDK | 编译工具、头文件、用户态运行库及配套开发环境的集合 | 安装 SDK 不能替代匹配的宿主机驱动 |
| CoreX 提供的 cudart、libcuda.so / .so.1 | 分别提供运行时接口和用户态驱动接口。容器需要解析到配套版本 | 库的兼容名称不能证明卡型。安装包存在也不保证动态加载器选中了它 |
| Linux 驱动与设备节点 | 驱动管理物理设备，容器通过映射访问。旧项目示例有 `/dev/iluvatar0`、`/dev/iluvatar1`、`/dev/itrctl` | 设备节点可见只说明访问条件之一，不能证明 PyTorch 算子正确 |
| libixml、ixsmi | 设备管理与状态检查。[安装说明](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/getting_started/installation.md#L53)列出宿主机驱动映射方式需要检查的库与工具 | ixsmi 能查看设备，不能判断某个 Layer 实际调用的内核 |
| Docker、镜像和启动脚本 | 隔离依赖、挂载权重与设备、配置服务参数 | 镜像标签不是完整运行环境。还要核对宿主驱动、挂载、实际导入的包及目标架构 |

`COREX_ARCH` 决定预编译扩展的目标，例如 ivcore11 或 ivcore30。根据 [插件构建说明](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/README.md)，目标选错可能出现扩展可加载但数值错误。需要同时保存设备型号、实际架构、编译目标与小算子的数值对照。

## 5. 分布式运行时，区分四种数据交换

| 机制 | 传什么 | 哪些场景用到 |
|---|---|---|
| ZeroMQ 与执行器进程通信 | 请求、输出、控制消息与调度任务 | 服务前端、引擎和执行器的进程协调。不同执行器可采用不同进程通信方式 |
| torch.distributed + [IluCommunicator](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/distributed/device_communicators/ilu_communicator.py#L72) | 进程组、局部激活和归约结果 | 插件从 torch ProcessGroup 建立 ixformer.distributed 通信组，通过 ixfd 调用 AllReduce、AllGather、ReduceScatter、Send/Recv 等。TP 合并张量分片，PP 在阶段间传激活 |
| MoE 通信适配 | token、专家映射及专家输出 | EP 按专家归属分发和合并。插件可用 AllGather/ReduceScatter，部分组合在所有 DP rank 都纯 Decode 时才切换低延迟 NVSM 路径。参见 [MoE 支持矩阵](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/2-moe-compute-and-weight-layout.md#L415) |
| [NIXL](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/distributed/kv_transfer/kv_connector/v1/ilu_nixl/connector.py)、[Mooncake Store](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/distributed/kv_transfer/kv_connector/v1/ilu_mooncake/connector.py) | KV 块、布局、位置和必要的量化信息 | 可选。NIXL 连接器可服务分离式 Prefill/Decode 的 KV 传输，Mooncake Store 可将 KV 卸载到主机 DRAM 供复用。单实例本地 KV 不要求搭建这些服务 |

**其它生态名称怎么理解**　[IxRT](https://github.com/Deep-Spark/iluvatar-corex-ixrt) 是另一套推理引擎。FlagOS 提供另一种多硬件接入方案。生态资料中的 ixBLAS、ixDNN、ixCCL 分别涉及线性代数、深度学习原语、集合通信，不能直接写成 vLLM 每一步的固定依赖。此快照能追到的边界是 ixformer、IxMM、IxInfer、ixfd 等接口；更下层是否转调其它库，应结合实际版本、库依赖和运行轨迹核实。

## 6. 到目标机上如何确认整条链路

下面的检查在目标 Linux 服务环境内运行，不安装软件、不修改配置。新起的 Python 进程用于核对环境。已有 worker 还要按实际启动命令、环境变量和加载轨迹复核。

```bash
command -v ixsmi && ixsmi
python - <<'PY'
import importlib.metadata as md
import importlib.util as util
import torch

for name in ("vllm", "vllm-iluvatar", "torch", "ixformer", "triton"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "distribution metadata missing")
for group in ("vllm.platform_plugins", "vllm.general_plugins"):
    print(group, [(e.name, e.value) for e in md.entry_points(group=group)])
print("torch path", torch.__file__)
print("devices", [torch.cuda.get_device_name(i)
                  for i in range(torch.cuda.device_count())])
from vllm.platforms import current_platform
print("platform", type(current_platform))
if util.find_spec("vllm_iluvatar") is not None:
    import vllm_iluvatar._C as ext
    print("extension", ext.__file__)
    if hasattr(torch.ops._C, "compiled_cuda_arch"):
        print("compiled target", torch.ops._C.compiled_cuda_arch())
PY
```

若有权限读取同一容器中自己的 GPU worker，可用以下命令查看已映射库。先把环境变量 `WORKER_PID` 设为目标 worker 的数字 PID，不能用 API 进程代替。

```bash
case "${WORKER_PID:-}" in
  ''|*[!0-9]*) echo "请指定数字 WORKER_PID" ;;
  *) awk '/libcuda|libcudart|libixformer|libcuinfer|libtorch|vllm_iluvatar/ {print $NF}' \
       "/proc/$WORKER_PID/maps" | sort -u ;;
esac
```

**证据强度**　包版本说明已安装；插件入口说明可发现；平台类和映射库说明进程选中或加载了什么；调用点计数和设备时间线才说明某次请求执行了什么。记录一个固定请求的 Prefill 和连续 Decode，分别采一次诊断轨迹与无诊断的性能基线。

| 症状 | 第一处检查 | 下一步 |
|---|---|---|
| 宿主机有卡，容器无卡 | 设备节点、权限、libcuda 与驱动配套 | 依次核对容器 ixsmi、torch 设备枚举和小张量计算 |
| 能枚举设备，但扩展导入失败 | PyTorch ABI、依赖库、扩展路径 | 检查实际加载的 libixformer、Torch 版本与编译目标 |
| 服务能启动但输出异常 | 权重映射、量化 scale、架构匹配、缓存布局 | 先固定输入比较单层，再对比 eager、图重放和连续多步 logits |
| 新算子已注册但没有加速 | 模型调用点、IR 优先级、参数条件、图融合 | 对比命中计数和设备时间线，分别看 Prefill、Decode |
| 增加卡数反而变慢 | 并行方式、每个 rank 的计算量、通信和等待 | 分离 TP 归约、EP 倾斜和 KV 传输，检查最慢 rank |

**建议的第一次实验**　用已跑通的单卡模型保留原配置，记录一个固定请求的输入长度和输出长度。选择一个 RMSNorm 层，追踪模型类 → IR 或直接调用 → ixformer 或原生设备实现 → 所在流。保存数值误差、内核名、每步时间和整请求延迟。确认这条路径后再做 [案例 7 的算子替换](../README.md)。
