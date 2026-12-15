# Qwen3.8 与 DeepSeek-V4-Flash 在天数智芯上的算子兼容与优化

[返回案例 7](../README.md) · [算子开发与 vLLM 接入指南](iluvatar-operators.md)

核查日期 2026-12-14。以下按官方原始检查点分析，2.4T 型号采用正式名称 Qwen3.8-2.4T-A95B。DeepSeek 采用 DeepSeek-V4-Flash，Base、0731、Pro 和 V4.1 要单独验收。插件依据 [vllm-iluvatar main 的固定提交](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/README.md) `329e8612`，没有在目标卡上运行。文中“有实现”指能追到代码，不保证任一设备、精度或拓扑均可用。

## 1. 先选验证路线

| 模型 | 现有生态能证明什么 | 首次验证时最重要的问题 |
|---|---|---|
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 插件有 Qwen4Exp 专用模型、QSA、GDN、PLE、门控残差和[运行态量化示例](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/examples/iluvatar-runtime-quant/Qwen/Qwen3.8-Flash-Next/fp8-inline.yaml)。另有 [FlagOS 天数方案](https://huggingface.co/FlagRelease/Qwen3.8-Flash-Next-BF16-iluvatar-FlagOS) | 先做 BF16 纯文本，验证分块前后状态一致。图文、低精度 KV、跨卡上下文并行要分开评估 |
| [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) | [上游 vLLM 0.31 注册表](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/registry.py#L197)有对应文本类。插件有可复用的 GDN、MoE 和 Q/K 融合实现，未找到该精确型号在天数上的整模验收结果 | 确认实际模型类、权重映射、门控语义和分片。先跑一个完整的四层周期，再安排集群 |
| [DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | [专用模型](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/model.py#L2)明确面向原始混合精度权重，包含加载校验、专家计算与 mHC。另有 [FlagOS 天数方案](https://huggingface.co/FlagRelease/DeepSeek-V4-Flash-iluvatar-FlagOS) | 区分原始 FP4 + FP8 与转换 W4A8，分测稀疏索引、压缩缓存和路由。不要用 V3 的 MLA 测试代替 |

**版本风险**　[0.27.1 发布说明](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/release/0.27.1/index.md#L59)明确排除 Flash Next。当前快照已出现相关实现，但[模型表](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/models/supported_models.md)的 Qwen3.8 家族条目不能替代具体检查点验收。当前插件要求 vLLM 0.31.x、CoreX ≥5.0.0、匹配的 PyTorch、Triton 和 ixformer。旧项目 CoreX 4.4.0 / vLLM 0.11.2 不继承这些结论。FlagOS 示例的 TP/PP 和原生插件限制也不能互换。

## 2. 三个模型的计算契约

数字来自 [Flash-Next 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)、[A95B 配置](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json)和 [V4-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)。头数均为切分前。表中 H 是隐藏维度，I 是单个专家的中间维度。

| 项目 | Flash-Next | 2.4T-A95B | V4-Flash |
|---|---|---|---|
| 架构入口 | Qwen4ExpForConditionalGeneration | Qwen3_5MoeForCausalLM | DeepseekV4ForCausalLM |
| 层数 / H / I | 48 / 2560 / 640 | 92 / 8192 / 2048 | 43 / 4096 / 2048 |
| 注意力 | 36 层 GDN + 12 层 QSA | 69 层 GDN + 23 层门控 GQA | 窗口 128，按层使用无压缩、4 倍 CSA 或 128 倍 HCA |
| GDN 的 QK / V 头 | 16 / 48，头维 128 | 16 / 128，头维 128 | 无 GDN |
| 另一条注意力路径 | Q/KV 头 24/2，头维 256 | Q/KV 头 64/4，头维 256 | 64 个 Q 头、1 个共享 KV 头，头维 512，输出分 8 组 |
| 路由专家 / 每 token 选择 / 共享 | 512 / 10 / 1 | 512 / 10 / 1 | 256 / 6 / 1，前 3 层按 token ID 查表 |
| 特殊状态 | GDN 状态、QSA 分组余量、PLE 历史、四路门控残差 | GDN 状态和常规分页 KV | 窗口 KV、压缩器状态、索引 K 和压缩 KV、四路 mHC |
| 额外能力 | 视觉编码、MTP | MTP | MTP / 投机解码 |

三者共用 Embedding、RMSNorm、Linear、局部 RoPE、专家与共享 FFN、LM Head、采样及分布式集合通信。MoE 的公共流程是评分或查表、选专家、token 排列、两次分组矩阵运算、门控激活和加权归并。**可以复用计算框架，路由语义、状态格式和权重布局必须按模型验证**。注意力索引 TopK、专家 TopK、词表采样 TopK 要分别计时。

## 3. Flash-Next 需要哪些专用算子

| 路径 | 必须兼容的计算与已有支撑 | 边界和优化机会 |
|---|---|---|
| Gated DeltaNet | 深度因果卷积、Q/K 归一化、gating、分块递推、逐 token 状态更新、门控 RMSNorm。配置的输出门是 sigmoid。[GDN 实现](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/mamba/gdn/ilu_qwen_gdn_linear_attn.py#L487) | 核对 ixformer 是否接受该激活参数，跟踪切换 Prefill/Decode 时的状态搬运。用完整序列对比分块加单步解码 |
| QSA | 4 个查询头、1 个索引 K 头，维度 128。每 4 个 token 聚成一个候选块，预算 512 块即 2048 token。[索引器](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/indexer.py#L239)已有打分与 TopK 展开，[注意力](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/attention.py#L241)消费稀疏索引 | 当前要求 BF16 Q/K/V 和主 KV，不支持 KV 量化或上下文并行。先测索引展开和非连续读取，再考虑直接消费块索引，保持因果掩码与不足 4 个 token 的尾组 |
| PLE | 层索引 2 的二元、三元 n-gram 映射、查表、投影、短卷积。[PLE](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/ple.py)和[请求状态](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/model_state.py)负责跨块历史 | 单独测大表随机读取与首包延迟。优先消除重复索引或拷贝，检查前缀命中、批次重排后历史是否属于正确请求 |
| Gated Residual | 4 分支、低秩 320，按输入调节读写。[HC 实现](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/hc.py)调用 ixformer | 追踪临时张量和小归约。用多层累计误差验证融合，不能直接复用 DeepSeek 的 Sinkhorn 混合 |
| 视觉与位置 | 完整多模态还需视觉 patch 投影、ViT、特征合并、注入和多轴位置。[模型](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/model.py#L1023)有视觉分支，但[配置](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/config.py#L20)剥离 MRoPE，[索引器](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/indexer.py#L118)要求一维位置 | 先将纯文本和图文列为两个验收项。图文应对照视觉特征、位置张量和首步 logits，仅能导入视觉塔不足以确认效果 |

[模型构造检查](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/model.py#L719)要求 Runner V2，拒绝 PP>1、EPLB、CPU offload、双批重叠及微批。图模式仅允许 NONE 或满足条件的 FULL_DECODE_ONLY。投机路径检查 method=mtp 且预测 token 数为预测层数的正整数倍，还要核对缓存模式。**线性层可量化不意味着 QSA KV 可量化**。

## 4. A95B 需要重点验证哪些兼容性

- **模型类**。官方是纯文本 `Qwen3_5MoeForCausalLM`。[插件 qwen3_5.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/models/qwen3_5.py#L121)显式覆写的是 `Qwen3_5MoeForConditionalGeneration` 等类。不能因为名称相近就认定文本模型命中融合实现。记录 worker 中实际模型和 Attention 类、投影调用及 kernel 名，未命中时再决定是否增加文本类适配。
- **GDN 与 GQA**。每四层前三层执行 GDN，第四层使用门控 GQA。输出门配置为 swish，插件 [GDN 代码](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/model_executor/layers/mamba/gdn/ilu_qwen_gdn_linear_attn.py#L242)将其映射为 SiLU。验证 16→128 头映射、FP32 递推状态、Q/K RMSNorm、64 维局部 RoPE、分页 KV 和输出门。该型号没有 Flash-Next 的 QSA、PLE 要求。
- **权重与通信**。先验证专家分片后 W13/W2 的顺序、共享专家归并和权重尺度。64 Q 头但只有 4 KV 头，TP 超过 4 时检查 KV 复制与显存。对比 TP、EP 与跨节点切分的每卡峰值、最慢 rank、专家不均衡和每步通信量。不要直接套用 Flash-Next 的量化匹配规则。
- **内存下限**。按 2.4 万亿参数粗算，仅 BF16 权重约 4.8 TB，理想 4 bit 也约 1.2 TB，均未计 scale、复制、状态和工作区。95B 是每 token 激活规模，不能据此规划整模显存。先确认目标卡型和集群拓扑，再确定分片。

## 5. DeepSeek-V4-Flash 的专用路径

| 模块 | 兼容要求 | 可验证的优化点 |
|---|---|---|
| 压缩注意力 | 局部滑窗、Q 低秩投影、部分 RoPE、attention sink、分组输出投影。CSA 在 4 倍压缩后用 64 个索引头、头维 128、TopK 512 选择候选，HCA 使用 128 倍压缩。逐层读取 compress_ratios | [原始 FP8 路径](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/fp8_attention.py#L2)大因果 TP1 Prefill 可 gather/反量化后用 BF16 稀疏计算，小片段与 Decode 保留打包分页路径。测反量化临时空间、KV 读取和切换点 |
| 稀疏索引 | 压缩、归一化、旋转、写缓存、MQA 打分、TopK、页映射。压缩比与物理缓存块大小是两个参数 | [attention.py 中的特定实现](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/attention.py#L2189)注明 block_size 16/32/64 有设备内核，256 回退参考路径。先确认实际走该文件及真实存储块大小，不把此限制套到独立 FP8 索引器 |
| mHC | 4 路状态、20 次 Sinkhorn 迭代，子层前后混合。[模型源码](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/model.py#L687)已在部分 Decode 形状融合 RMSNorm 与 pre | 对比命中和未命中形状，检查中间矩阵、读写和数值稳定性。先找限制条件再扩展 |
| MoE | 前三层依赖 input IDs 的 hash 表，后续用 sqrt(softplus) 评分和校正偏置选 Top6。验证权重归一化、1.5 路由缩放、共享专家、限幅 SwiGLU（10） | [路由实现](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/model.py#L398)及[TopK 包装](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/_custom_ops.py#L477)。分别测查表与评分路径，防止把 V3 的 sigmoid 分组路由用于 V4 |
| 低精度与 EP | 官方 Flash 为 FP4 专家与 FP8 混合，插件有 MXFP4 → IxMMFP4FP8Backend，以及转换 W4A8 路径。[权重与后端](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/model.py#L15) | 校验 scale、重排和未消费权重，分测纯 Decode 与混合批。只有所有相关 rank 满足条件时才比较低延迟 EP，记录最长等待 |

## 6. 双卡 32 GiB 环境的实验顺序

这三款原始检查点均超出两张 32 GiB 卡的全 GPU 常驻容量。双卡可以验证缩小后的单层和分片。以下顺序按跨模型复用价值安排，未给出未经实测的提速比例。

| 优先级 | 实验 | 固定条件与决策依据 |
|---|---|---|
| P0 | 三组真实形状的 MoE | 保留 H/I、E/k 生成路由，计算部分只分配少量本地专家，用参考实现模拟剩余分片。测 T=1/8/64/512，区分均匀、热点、空专家。分别报告路由、重排、GEMV/GEMM、归并和通信，标注模拟范围 |
| P0 | 两款 Qwen 的 GDN | 对比 V 头 48/128、sigmoid/SiLU，测全长与分块加递推。核对输出和最终状态，观察状态复制占比 |
| P1 | Flash-Next QSA 和 PLE | 长度 3/4/5、2047/2048/2049 和更长输入。比较候选块、首步 logits、前缀复用。先解决错误或回退，再评估低精度 KV |
| P1 | V4 压缩与索引 | 覆盖 4、128 边界前后，候选数量跨过 512。对照实际 backend、有效索引数、误差、每 token 读取字节及 P95，确认后再扩展块大小 |
| P2 | 实际集群验收 | 统一权重、上下文、负载和并行布局，对比吞吐、TTFT、TPOT、显存、失败率和输出质量。双卡模拟无法证明整模或跨机性能 |

**优先复用的测试**　插件已有 [GDN](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/model_executor/layers/mamba/gdn/test_ilu_qwen_gdn_linear_attn.py)、[Flash-Next 门控](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/models/qwen4_exp/test_gdn_sigmoid.py)、[Qwen3.5 注册](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/model_executor/models/test_ilu_qwen3_5.py)、[V4 压缩器](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/model_executor/models/test_ilu_deepseek_v4_compressor.py)和 [V4 FP8 EP](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/model_executor/models/test_ilu_deepseek_v4_fp8_ep.py) 用例。先确认这些用例使用真实设备还是 mock，再将上述形状加入基准。
