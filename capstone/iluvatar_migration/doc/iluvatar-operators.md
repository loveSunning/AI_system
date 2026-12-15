# 天数智芯 GPU 算子开发与 vLLM 接入指南

[返回案例 7](../README.md) · [Qwen3.8 与 DeepSeek-V4-Flash 的算子兼容、限制和优化实验](model-compatibility.md)

面向 Qwen、DeepSeek 推理开发者。分析日期 2026-12-14，依据 [Deep-Spark/vllm-iluvatar 固定源码](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/README.md) 的 main 快照 `329e8612db11a42b83aab40e70855b7a7ec049db`。下文的源码链接均固定到该提交。本文是源码审查，未在天数 GPU 上跑性能或精度测试。

**开发建议**　想学插件接入，先做 Fused Add RMSNorm 的等价替换。想优化 MoE，先测分组路由、Token 重排和两次专家矩阵乘法的独立耗时。想改善当前单请求生成，先确认实际模型和 Linear 热点。Dense 模型不会走专家路由，优化 MoE 对该服务没有直接收益。

## 1. 支持范围和证据

### 先分清两个环境

| 环境 | 已知条件 | 可得出的结论 |
|---|---|---|
| 现有 AIagent 的 `script/corex-llvm` | 文档记录 CoreX 4.4.0、厂商 vLLM 0.11.2+corex.4.4.0、两张 32 GiB 卡。示例配置是 GPU 0 上 Qwen2.5-7B-Instruct，GPU 1 上 Qwen3-Embedding-0.6B | 适合做旧环境基线。服务别名含 qwen3 不能证明生成模型是 Qwen3。卡型、已安装包和实际权重均需上机确认 |
| 公开插件当前主线 | [构建要求](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/README.md)为 vLLM ≥0.31.0 且 <0.32.0，CoreX 驱动与运行时 ≥5.0.0，CoreX PyTorch ≥2.10.0，ixformer ≥0.7.0，还需匹配的 Triton | [0.31.0 发布说明](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/release/0.31.0/index.md)给出的配套环境是 x86_64、CoreX 5.0.1、Ubuntu 24.04、Python 3.12。新插件应放到独立的配套环境，不能直接装进上述旧容器 |

[旧版 Qwen3-Next 部署示例](https://github.com/Deep-Spark/DeepSparkInference/blob/master/models/nlp/llm/qwen3-next-80b-a3b/vllm/README.md)和 [DeepSeek-V3.1 示例](https://github.com/Deep-Spark/DeepSparkInference/blob/master/models/nlp/llm/deepseek-v3.1/vllm/README.md)列出过 MR-V100 的 4.4.0 环境。它们不能证明任意两张 32 GiB 卡能装下整模，也不能证明当时使用了当前插件。FlagOS 的 [Qwen3.8-Flash-Next 方案](https://huggingface.co/FlagRelease/Qwen3.8-Flash-Next-BF16-iluvatar-FlagOS)使用另一套插件，不能混用启动参数。

### 如何理解“原生支持”

这里按软件实现归类。**自带内核**表示能在插件中读到 GPU 实现，**库实现**表示能定位到 ixformer 等库的实际调用，**组合实现**表示插件编排多个步骤。三者均可能在卡上执行。仅有模型名称、schema 声明或导入成功，无法证明设备实现可用。是否存在硬件专用指令还需要编译产物或指令文档。

[模型与运行态量化表](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/models/supported_models.md)列出 Qwen3、Qwen3.8 的 W8A8，Qwen3.5、Qwen3.6-35B-A3B 和 DeepSeek-R1、V3.1、V3.2、V4、V4.1-Flash 等的 W4A8。该表同时收录提供量化配置的模型，不能推出所有检查点、精度和并行组合均已验证。Qwen3-Next、Qwen3.8-Flash-Next 以及使用 Qwen 骨干的 R1 蒸馏版要分别核对模型配置。

| 常用算子族 | 当前可确认的实现 | 边界与源码 |
|---|---|---|
| RMSNorm、残差融合、Q/K 归一化 | 库实现。C++ 兼容入口和 Python 包装都能调用 ixformer | [C++ 入口](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/community/layernorm.cpp#L20)、[Python 入口](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/_custom_ops.py#L148)。需区分输出缓冲区与残差更新 |
| SiLU × Up、带 clamp 的激活 | 库实现，普通与带限幅参数的路径分开 | [激活包装](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/_custom_ops.py#L80)，核对 gate/up 顺序、限幅和缩放 |
| RoPE、QK RMSNorm + RoPE + Gate | 自带内核，普通 RoPE 可原地旋转 Q/K，融合版按 token 分块，warp 遍历 head | [普通版](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/community/pos_encoding_kernels.cu)、[融合版](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/plugin/fused_qk_norm_rope.cu)。部分旋转、交错布局及特殊 head 维度要分别验证 |
| Linear、量化 GEMM/GEMV | 组合实现，加载后选择权重布局、量化方式和计算后端 | [FP8 Linear 设计](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/1-fp8-linear-compute-and-weight-layout.md)。MoE 专用 GEMV 不能替代任意 Dense Linear |
| Flash Attention、KV 写入与量化 | ixformer 提供变长 Attention，插件扩展注册 reshape/cache、DSA INT8 等入口 | [平台设计](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/iluvatar_plugin_design.md)、[算子绑定](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/torch_bindings.cpp#L24)。检查缓存格式和 scale 的粒度 |
| MLA Prefill / Decode | Prefill 复用变长 Attention，Decode 有 ixformer 的普通、INT8 和融合 KV 路径 | [IluMLAImpl](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/v1/attention/backends/mla/ilu_mla.py)。有专用后端不代表不同稀疏注意力结构通用 |
| Causal Conv1D、Gated DeltaNet | Qwen 路径有卷积、gating、分块预填充、递推解码、门控归一化 | [GDN 调用链](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/mamba/gdn/ilu_qwen_gdn_linear_attn.py#L487)。需核对状态布局、激活参数及 ixformer ABI |
| MoE Softmax/Sigmoid TopK、分组路由 | 库实现，普通路由使用 `moe_fused_topk_bias`，分组路由使用 `moe_grouped_topk` | [普通路由](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/_custom_ops.py#L407)、[分组路由](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/fused_moe/router/ilu_grouped_topk_router.py#L35)。与采样阶段词表 TopK 无关 |
| MoE 排列、专家计算与合并 | 组合实现，含 token index、expand、group GEMM/GEMV、激活和 reduce | [W16A16 源码](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/fused_moe/fused_moe.py)、[量化 MoE 设计](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/2-moe-compute-and-weight-layout.md)。FusedMoE 是执行接口，可能启动多个内核 |

### 明确不支持、限制与尚待验证

| 状态 | 具体组合 | 工程处理 |
|---|---|---|
| 明确拒绝 | [IluMLAImpl 初始化](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/v1/attention/backends/mla/ilu_mla.py#L352)拒绝 FP8 KV、非 Decoder、启用 ALiBi、滑窗或 logits soft cap | 只针对该 MLA 后端。不能推断所有 Attention 都不支持滑窗或 FP8 |
| 明确拒绝 | 同一后端 DCP 大于 1 且开启 INT8 MLA。Decode 已有 INT8 Kernel，但 Prefill 的 KV gather 只接受 FP16/BF16 | 改用 DCP=1 或关闭 INT8 MLA。若业务必须同时启用两者，优先补齐 gather 与 scale 传递 |
| 明确限制 | [MoE 支持矩阵 §8](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/2-moe-compute-and-weight-layout.md#L385)中，150 上的 `ixmm_w4a8_nn` 和 `ixinfer_w4a8_nn_v1` 不支持 BatchedExperts。该文档中的 MXFP4、block-FP8 Method 不支持 EPLB | 核对具体方法与通信组合。W4A8 要求专家连续放置，不要用其它后端的测试结果代替 |
| 快路径不适用 | [BF16 NN 条件](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/bf16_moe_design.md#L55)排除专家 bias、LoRA、EPLB、部分 DeepEP 配置等，且需满足布局和对齐约束 | 检查 TN 路径单独的准入条件。NN 失效并不保证能回退 |
| 尚待验证 | 任意 Dense FP16/INT4 GEMV、同名 `moe_align_block_size` 的独立设备实现、旧版 4.4.0 的逐算子覆盖 | 先查安装包、实际调用和 profiler。已有等价工作流时，缺少同名函数不构成功能缺口 |

## 2. vllm-iluvatar 做了什么，哪些组件在支撑

```text
vLLM 请求调度与模型执行
  ├─ 平台入口 register_platform → IluPlatform → Worker、Attention、通信选择
  └─ 通用入口 register_general → 模型注册、运行时适配、算子接入
       ├─ 上游 torch.ops._C → 插件 _C.so → 自带 GPU 内核或 libixformer
       ├─ vllm._custom_ops / IR / 层覆盖 → ixformer 或插件算子
       └─ 专用模型、量化方法、MoE 和 KV 后端 → 计算库与通信实现
                    ↓
      CoreX PyTorch / Triton / 编译工具链 / Runtime / 驱动 / GPU
```

| 工作 | 插件负责的内容 | 依赖与分工 |
|---|---|---|
| 发现与初始化 | [pyproject 入口](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/pyproject.toml#L14)和[初始化代码](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/__init__.py)向 vLLM 注册平台和通用插件 | 安装后由 vLLM 发现。平台表现为 CUDA-like，要确认实际分发到哪个 forward，不能假设必进 `forward_oot` |
| Python 接口兼容 | [设计文档](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/iluvatar_plugin_design.md)说明 import hook、签名核对、模块替身和 IR 算子注册 | 部分上游 FlashAttention 导入被替换为 ixformer 接口。仅用于导入的 stub 不能当作可计算内核 |
| 原生扩展 | [torch_bindings.cpp](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/torch_bindings.cpp)注册 schema、设备实现和部分 Meta 实现 | CoreX PyTorch 提供 dispatcher，CoreX 工具链将 .cu 编译到目标 ivcore。C++ 包装可能只负责转发 |
| 数学库与算子库 | 按芯片、布局、dtype、形状选择实现，准备权重和 workspace | ixformer 提供推理算子和分布式原语。IxMM、IxInfer 是部分矩阵计算后端，镜像构建还涉及 libcuinfer。Triton 可覆盖部分计算，不能假定所有算子均由 Triton 生成 |
| 模型和量化 | [社区模型接入](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/guides/2-how-to-quickly-adapt-a-community-model.md)、[专用模型接入](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/guides/3-how-to-add-an-iluvatar-optimized-model.md)、[运行时量化](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/guides/8-how-to-use-iluvatar-runtime-quant-via-additional-config.md) | 处理权重映射、重排、scale、特殊状态以及模型特有的数据流。错误的权重布局可能有输出但精度错误 |
| 执行与通信 | Model Runner V2、KV 布局、图捕获、TP/DP/EP、NIXL KV 传输 | [IluCommunicator](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/distributed/device_communicators/ilu_communicator.py)使用 ixformer.distributed。[DP/EP 指南](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/guides/5-how-to-use-dp-ep.md)说明并行接入。NIXL 的 KV 传输与专家 token 分发是两项工作 |

**源码可见性的边界**　能看到 `fused_qk_rmsnorm_rope_gate_kernel` 的线程组织，也能看到 `ixf_ops.moe_fused_topk_bias` 的参数；后者的内部排序算法、指令、访存和实际耗时需要对应版本的 ixformer 源码或分析工具确认。插件没有捆绑完整的外部库源码。

## 3. 深入 MoE，从路由到专家计算

令 T 为本次输入 token 数，H 为隐藏维度，E 为专家数，k 为每个 token 选择的专家数。TopK 产生 [T,k] 的 ID 和权重，未分片时最多有 T×k 行需要处理。每个专家的实际行数 Mₑ 随请求变化。只测固定大矩阵吞吐会掩盖小 M、负载倾斜和空专家的开销。

1. **路由**。从 [T,E] logits 选择专家。普通 TopK 与带分组、校正偏置的路由分开处理。必须验证偏置是否只参与选择、权重从哪一份分数取值、何时归一化和乘缩放系数。不能拿 Softmax TopK 直接替代 DeepSeek 的分组路由。
2. **排列**。建立 token 到专家的映射及逆映射。现有实现使用 token index 和 expand，因此移植上游块对齐算子之前，先确认后续 GEMM 是否消费相同索引、填充约定和计数。
3. **计算**。W13 产生 gate/up，执行 SiLU×Up 等激活，再用 W2 投影回 H。按原 token 聚合专家输出，应用路由权重。共享专家和跨卡归约由外层另行处理。
4. **通信**。先区分 TP 与 EP。EP 还需确认本地专家范围、远端分发和合并。测每个 rank 的等待时间，不能只看平均 GEMM 耗时。

### 同一个 FusedMoE 入口背后有哪些不同实现

| 分支 | 源码可确认的执行过程 | 最先检查的开销 |
|---|---|---|
| [BF16 NN](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/fused_moe/fused_moe.py#L181) | GPU 生成双向映射，expand 到 T×k 容量，两次 `moe_w16a16_group_gemm_ixmm` 中间插入激活，最后 gather/reduce | IDs 是否已是连续 int32，权重是否连续 FP32。检查空行、临时空间和多余转换 |
| [W16A16 TN，非 EP 纯 Decode](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/fused_moe/fused_moe.py#L287) | `moe_compute_token_index_for_decode` → expand → 两次 `moe_w16a16_group_gemv` 与激活 → reduce | 小请求是否被识别成纯 Decode，混合批是否改变路径 |
| [TN 通用或 EP](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/fused_moe/fused_moe.py#L392) | 通用或 EP token index，主机侧计数，expand，分组 GEMM、激活和归约 | 用时间线确认计数是否导致主机等待。不能仅凭出现 host counts 就认定瓶颈 |
| [W4A8 分组 GEMV](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/ilu_w4a8_gemv.py#L23) | 检查架构、后端注册及形状支持，符合条件才选择性能路径 | 记录 backend、打包和 scale，分开统计加载期 repack 与每步计算 |
| [混合 EP](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/2-moe-compute-and-weight-layout.md#L415) | 文档中的 Hybrid 配置以 AllGather/ReduceScatter 为基础，所有 DP rank 都是纯 Decode 时才转入 NVSM dispatch/combine 与 batched experts | 记录最慢 rank、各专家行数、通信字节和等待。不能把这个组合泛化为任意 DeepEP 后端 |

[BF16 设计说明](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/design/bf16_moe_design.md#L77)强调 NN/TN 权重布局在加载时确定。比较两者需分别加载正确布局，不能只改 forward 的算子名称。建议最先测三件事，包括是否命中预期分支、是否重复转换或复制、专家计算和通信各自在关键路径上占多少时间。

## 4. 图片中的 12 个算子，哪些值得开发

下表的优先级是工程建议。学习收益与上线收益分开判断。当前双卡服务优先测 Dense Decode 和 Embedding Prefill；MoE、GDN、MLA 可用合成张量单独研究。

| # | 候选 | 已有基础 | 建议与值得投入的条件 |
|---:|---|---|---|
| 1 | RMSNorm | ixformer 和兼容入口 | **入门**。做参考实现和带宽基线，测不同 H、尾部和累加精度。厂商实现已接近带宽上限时停止单独优化 |
| 2 | Fused Add RMSNorm | 已有融合接口 | **首个接入项目**。比较分离版、厂商融合版、自研版的耗时与读写量。必须同时校验归一化输出和更新后的 residual |
| 3 | SiLU And Mul | 已有普通与限幅版 | **低优先级**。若激活后紧接量化且存在中间写回，研究激活与量化融合，保留 clamp 语义 |
| 4 | RoPE | 自带基础版和融合版 | **优先读源码**。特殊位置布局导致拆分或复制时再扩展。用非连续 Q/K、部分旋转、交错布局验证 |
| 5 | FP16 GEMV | MoE 分组路径可见，Dense 需另查 | **当前生成服务优先测**。用真实投影 K/N 对比 M=1、2、4、8、16 的现有 Linear 与候选实现，寻找 GEMV/GEMM 切换点 |
| 6 | INT4 GEMV | 有 W4A8 MoE 等特定实现 | **量化需求驱动**。先确定 W4A16 或 W4A8、group size、零点和打包格式。若每步完整反量化再 GEMV，评估按块解包计算 |
| 7 | Fused TopK | 已有普通、分组和偏置路径 | **MoE 第一项**。先测路由和 padding 处理。只有存在回退、多次读写或特殊评分需求时再写内核 |
| 8 | MoE Align Block Size | 已有等价排列工作流 | **MoE 第二项**。优先研究索引、前缀和、逆映射和填充率。若下游需要分块索引再独立实现 |
| 9 | Grouped GEMM | 已有 IxMM 和 ixformer 路径 | **最适合延续 HGEMM 学习**。测均匀、长尾、单热点、空专家下的有效吞吐，确定小 M 调度或 tile 浪费后再优化 |
| 10 | Fused MoE | 已有多阶段编排 | **后做集成**。复用 7–9，先消除一次可量化的 expand、转换或中间写回，比较整层延迟，不要求合成一个内核 |
| 11 | Gated DeltaNet | 分块、递推、卷积与状态管理已有实现 | **Qwen 专项**。状态复制或特定形状回退时投入。逐 token 与分块结果、最终状态、连续多轮解码都要对照 |
| 12 | MLA Decode | 有融合和 INT8 路径 | **DeepSeek 专项**。长上下文优先测 KV 读带宽。若要 DCP + INT8，先补 Prefill gather，单改 Decode 无法解锁 |

**选择标准**　性能项目先估算上限。若某段在串行关键路径上占 5%，即使耗时减半，整体加速也只有 1/(0.95+0.05/2) ≈ 1.026 倍。通信和计算重叠时要用端到端时间线重新判断。对于缺失功能，则以正确跑通目标组合为首要验收条件。

## 5. 自定义算子开发与接入

### 选择最小改动范围

| 需求 | 接入方式 | 需要改什么 |
|---|---|---|
| 上游已有完全相同的 `torch.ops._C` 接口，插件尚未提供 | community C++ 实现 | 按上游 schema 在 `csrc/community` 实现，补头文件、构建列表和设备绑定。调用点走 dispatcher 时无需改模型 |
| 新增融合签名，或改变输入输出 | plugin C++ 实现 + OOT 层覆盖 | 在 `csrc/plugin` 增加独立算子，注册 schema、设备和必要的 Meta 实现；明确替换调用点 |
| 试验新算法，尚未确定是否上线 | 独立 PyTorch 命名空间或 Triton，外加薄包装 | 先用 `torch.ops.ai_system.*` 或 Python 函数做 A/B。每个 worker 都要加载，注册本身不会改变 vLLM 的执行路径 |
| 同名 Python 包装已有其它后端实现 | 沿插件已有 `_custom_ops` 覆盖、IR 注册或层覆盖 | 跟踪真实调用点，确认参数、别名和返回值一致。不要重复注册已存在的同名同设备实现 |
| 改专家权重布局或量化格式 | MoE method、loader、计算 backend | 权重加载和执行必须配套。涉及 EP 时还需对接标准/批量通信接口 |
| 改 KV 或递推状态格式 | Attention / Mamba backend | 同时处理缓存规格、元数据、Prefill、Decode、图捕获以及必要的状态复制 |

### 两个可以照着读的真实例子

- **同名接口**　[rotary_embedding](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/community/pos_encoding_kernels.cu) → [注册表](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/torch_bindings.cpp#L26) → 上游 `torch.ops._C.rotary_embedding`。保留 Q/K 原地修改约定。
- **插件新增接口**　[apply_rotary_emb.cu](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/plugin/apply_rotary_emb.cu) → [CUDA 和 Meta 注册](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/csrc/torch_bindings.cpp#L91) → [ApplyRotaryEmb 的 OOT 子类](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/rotary_embedding/common.py#L28)。这里覆写的是 `forward_cuda`，内部显式调用 `torch.ops._C.apply_rotary_emb`。照搬只实现 `forward_oot` 的通用教程可能无法命中。

完整开发步骤见[插件新增算子指南](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/guides/1-how-to-add-a-torch-ops-c-operator.md)。

### 练习：用 Fused Add RMSNorm 打通闭环

1. 固定契约。先读取 [layernorm.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/layernorm.py#L84) 和 [ixformer 包装](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/_custom_ops.py#L168)，这里底层返回非空结果时直接返回，否则把已更新的 `(x, residual)` 返回。先做无别名、连续、FP16/BF16 的实验接口。
2. 写数学参考。下例用 FP32 计算，返回新张量，专门用作数值对照。若产品路径在加法后先舍入到输入精度，应再增加对应舍入顺序的参考版本。

```python
import torch

def add_rms_reference(x, residual, weight, eps):
    summed = x.float() + residual.float()
    inv = torch.rsqrt(summed.square().mean(dim=-1, keepdim=True) + eps)
    y = summed * inv * weight.float()
    return y.to(x.dtype), summed.to(residual.dtype)
```

3. 先单独验证内核。每行累加平方和，做块内归约，再缩放和写回。对齐不足时做尾部保护。大 H 需要比较二次读取与寄存器占用。不要把参考代码直接当作原地设备实现。
4. 给候选实现独立名称，按真实上层契约处理 residual 写回与别名。未覆盖的 dtype、布局或 residual 为空时走保存的原始路径。不得在覆盖函数里递归调用自身。动态 shape 要验证 Meta/FakeTensor、图捕获和重放。
5. 在 worker 初始化时注册，默认保留原路径，用单独开关选候选路径。对同一输入克隆两份后分别执行，防止原地更新污染对照。通过 profiler 中的候选 kernel 名或临时计数确认命中。
6. 对照单算子、单层、整模三组数据。如果数值、显存或尾延迟退化，可以关闭开关并重启 worker 恢复。

## 6. 目标机核查与验收

### 先盘点，再构建

在现有 Linux 容器内先执行只读检查。记录 GPU 型号、驱动和镜像摘要。包缺失可能表示使用旧厂商分支或模块由其它发行包提供，不能按单个包名判断硬件能力。

```bash
python - <<'PY'
from importlib import metadata, util
import torch
for name in ("torch", "triton", "ixformer", "vllm", "vllm-iluvatar"):
    try:
        print(name, metadata.version(name))
    except metadata.PackageNotFoundError:
        print(name, "distribution not found")
for name in ("vllm", "vllm_iluvatar", "ixformer"):
    spec = util.find_spec(name)
    print(name, spec.origin if spec else "module not found")
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY
```

以下只适用于新插件的配套开发环境。在插件仓库根目录构建，先按设备资料确认 `COREX_ARCH`。项目 README 特别提示，架构错误时扩展可能加载成功却给出错误结果。不要从显存容量猜测架构。

```bash
# 仅在与该快照匹配的独立 CoreX 环境中执行
: "${COREX_ARCH:?请先按目标 GPU 设置并导出 COREX_ARCH}"
export COREX_ARCH
bash build_vllm_iluvatar.sh && bash install_vllm_iluvatar.sh
```

构建成功后，在能导入已安装扩展的环境核查平台与设备。下例的 CUDA 是插件采用的分发键。

```python
import torch
import vllm_iluvatar._C
from vllm.platforms import current_platform

print(current_platform)
print(torch.ops._C.compiled_cuda_arch())
for name in ("rms_norm", "rotary_embedding", "apply_rotary_emb"):
    op = "_C::" + name
    print(op, torch._C._dispatch_has_kernel_for_dispatch_key(op, "CUDA"))
```

这是版本相关的 PyTorch 内部诊断接口。缺少 schema 可能抛异常，需先排查扩展加载与包版本。返回 True 只证明注册，不能证明模型调用，也不会覆盖仅通过 Python 或 ixformer 访问的算子。

在已安装测试依赖的插件仓库运行以下现有用例，另为新实现补独立测试。

```bash
python -m pytest -q tests/kernels/core/test_apply_rotary_emb.py
python -m pytest -q tests/model_executor/layers/fused_moe/test_ilu_grouped_topk_router.py
python -m pytest -q tests/model_executor/layers/mamba/gdn/test_ilu_qwen_gdn_linear_attn.py
```

### 一次可复现的测量

| 范围 | 输入与边界 | 验收数据 |
|---|---|---|
| Norm / Linear | 从模型读取 H、K、N，T 取 1、2、4、8、16、128、512。补零输入、非对齐、非连续、残差为空 | 输出与残差分别报告最大绝对误差、相对误差、NaN/Inf、耗时、额外内存。按 dtype 与参考误差确定容差 |
| MoE | 先用小尺寸合成权重，再按真实模型取 E/k。覆盖均匀、局部热点、空专家、重复分数、无本地 token、混合批 | 对照专家 ID、权重、逆映射和最终输出。平分时按路由协议处理。记录每专家 M、有效行/填充行、最慢 rank 和重排占比 |
| GDN / MLA | Prefill 与 Decode 分测，检查分块、跨页、长短序列混合、连续多步以及缓存复用 | 对照每步输出和最终状态，分别记录状态复制、KV 读取、峰值显存和每步延迟 |
| 服务 | 同权重、同精度、同输入与生成长度、同并发、同图模式，分别测试原版与候选版。生成和 Embedding 分开测 | 生成报告 TTFT、TPOT、输出 token/s、P95、失败率；Embedding 报告输入 token/s、条/s、P95 和向量误差 |

建议先预热 20 次，计时 100 次，独立重复 3 轮，再按抖动增加样本。单卡用设备事件或同步后计时，多卡报告最慢 rank 及端到端墙钟时间。把首次编译、捕图、权重重排与稳态执行分开。性能测试关闭诊断日志，另采一份短时间线确认路径。生产是否采用以业务指标和可复现收益决定。

**建议保存的记录字段**

```text
commit, image_digest, gpu, arch, driver, corex, torch, ixformer, vllm,
model_revision, layer, dtype, shape, layout, quant, tp, ep, graph_mode,
backend, kernel, max_abs_error, max_rel_error, p50_us, p95_us, peak_mib,
ttft_ms, tpot_ms, throughput, failures, fallback_reason
```

**最终判断**　当前可以据源码确定已有实现及部分明确限制。尚未获得用户目标卡的实际分支、精度、性能与通信轨迹，因此不对任何内核给出预估加速倍数。优先交付可重复的路径验证和基线，再依据瓶颈决定改插件调度、补库接口，还是写新内核。
