# 案例 7 · 四阶段 vLLM 算子改造计划

[返回目录](../README.md) · [环境部署](corex-5.0.1.md) · [软件栈](software-stack.md) · [算子接入](iluvatar-operators.md) · [模型兼容性](model-compatibility.md)

**第一阶段进行中。** [Fused Add RMSNorm 独立算子](../experiments/01_add_rms/README.md)已通过 NVIDIA 本机回归，待做 CoreX 实机、插件和整模验收。

目标是在天数 GPU 上依次完成四个可切换、可验证、可回退的 vLLM 算子改造。每次只更换一个计算入口，保留厂商实现作为对照。开发基线为 CoreX 5.0.1、vLLM 0.31.0 和 [vllm-iluvatar 源码快照 329e8612](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/README.md)。先对照实际镜像源码，若版本有差异，记录真实调用点和提交号。

## 去哪个仓库找代码

2026-12-14 核对 [DeepSparkInference 的模型目录](https://github.com/Deep-Spark/DeepSparkInference/tree/9bef830c464c945dee8b2490fd6286c1d449f515/models/nlp/llm)及 release/26.09、release/26.06 的文件树。可使用其中的 Qwen3-8B 部署示例，未找到 Qwen3.8-Flash-Next 或 DeepSeek-V4-Flash 的专项目录。Qwen3-Next-80B-A3B 和 DeepSeek-V3.1 不能代替这两个目标模型。

以下入口已在 **vllm-iluvatar 的 release/v0.31.0 提交 e4cf1cf0** 中核对。后文 main 链接用于阅读，动手前按实际安装版本比对。

| 阶段 | 可修改的插件入口 | 证据边界 |
|---|---|---|
| 1 | [归一化 IR 提供者](https://github.com/Deep-Spark/vllm-iluvatar/blob/e4cf1cf048624bac6c2f923edb6333351c2fe370/vllm_iluvatar/kernels/ilu_ops.py) | 先验证 Qwen3-8B 的带残差路径是否命中 |
| 2 | [IluFlashAttentionImpl.forward 的缓存写入与 Prefill 分支](https://github.com/Deep-Spark/vllm-iluvatar/blob/e4cf1cf048624bac6c2f923edb6333351c2fe370/vllm_iluvatar/v1/attention/backends/ilu_flash_attn.py#L1051-L1096) | 原分支通过 `flash_attn_varlen_func` 读取分页 KV。候选只在当前输入包含完整 K/V 时直接读取输入张量 |
| 3 | [Flash-Next 配置](https://github.com/Deep-Spark/vllm-iluvatar/blob/e4cf1cf048624bac6c2f923edb6333351c2fe370/examples/iluvatar-runtime-quant/Qwen/Qwen3.8-Flash-Next/fp8-inline.yaml)对应 qwen4_exp_text，见 [HC 调用点](https://github.com/Deep-Spark/vllm-iluvatar/blob/e4cf1cf048624bac6c2f923edb6333351c2fe370/vllm_iluvatar/models/qwen4_exp/hyperconnection.py#L163) | 插件提供模型适配及包装，原始融合计算调用 ixformer |
| 4 | [V4-Flash 模型](https://github.com/Deep-Spark/vllm-iluvatar/blob/e4cf1cf048624bac6c2f923edb6333351c2fe370/vllm_iluvatar/models/deepseek_v4/model.py#L2)和 [Decode 索引更新](https://github.com/Deep-Spark/vllm-iluvatar/blob/e4cf1cf048624bac6c2f923edb6333351c2fe370/vllm_iluvatar/models/deepseek_v4/fp8_attention.py#L449) | 原始混合精度路径调用 ixformer；转换权重可能走其它分支 |

阶段二至四先在插件调用点旁接入自研实现，原库作为对照。若要直接修改厂商内核内部算法，需另行取得对应版本的 ixformer 源码。插件存在调用点不能证明镜像内已包含相同代码，也不能替代目标卡整模实测。

## 里程碑与执行顺序

| 顺序 | 预计投入 | 模型和交付算子 | 完成后应能证明 |
|---|---|---|---|
| 准备 | 1–2 人日 | 固定镜像、设备、权重及测量脚本 | 原版 Qwen3-8B 正常生成，能取得同卡基线 |
| 1 | 3–5 人日 | Qwen3-8B · Fused Add RMSNorm | 自定义内核在真实 vLLM 请求中执行，残差正确，开关可退回原版 |
| 2 | 6–9 人日 | Qwen3-8B · 自定义 FlashAttention-2 Prefill 融合 | 变长 GQA 因果前向命中候选，缓存可供后续 Decode 复用，越界场景回退 |
| 3 | 5–7 人日 | Qwen3.8-Flash-Next · HC Combine + Grouped Gemma RMSNorm | 四路门控写入与分组归一化在插件真实层中生效，多层误差可控 |
| 4 | 8–12 人日 | DeepSeek-V4-Flash · CSA Decode 分段 TopK 索引更新 | 变长批次的有效索引、边界、缓冲区复用和下游稀疏注意力结果正确 |

预计 **23–35 人日**，按一人已有基本 GPU 编程经验估算，不含驱动升级、等待集群和大模型权重下载时间。先在 Qwen3-8B 上分别完成 Add RMSNorm 和 FA2 的整模验证，再验证第三阶段的门控残差层和第四阶段的索引器。阶段三、四的整模验收可以在资源到位后补做，报告要标明尚未验证的范围。

## 准备 · 建立可重复的对照

- [ ] 按[部署指南](corex-5.0.1.md)检查宿主驱动、设备架构、镜像摘要、插件与 ixformer 版本。确认目标 GPU 匹配镜像的 ivcore11 编译目标。记录测试时每张卡的可用显存。
- [ ] 确认实际权重为 `Qwen/Qwen3-8B`，记录 revision、tokenizer、模板、dtype、量化和并行配置。使用 7501 端口完成一次非空生成。不要只看 API 别名。
- [ ] 将 `$HOST_PROJECT_DIR/capstone/iluvatar_migration` 同步到天数宿主机，确认容器内 `/workspace/AI_system/capstone/iluvatar_migration` 可读。保留原始镜像及依赖清单。
- [ ] 建立共用测试程序。A 为未改动的默认实现，B 为候选内核，另有 FP32 数学参考。每次用相同输入的独立副本运行。记录阶段、形状、执行分支、kernel 名、回退原因、数值误差、耗时和峰值显存。
- [ ] 在真实 worker 验证[提供者补丁](../experiments/01_add_rms/provider.patch)的 `AI_SYSTEM_ILU_OP=off|add_rms` 开关。默认 off，修改后重启 worker。后续阶段计划增加 `fa2_prefill`、`hc_norm` 和 `csa_topk`。

## 阶段 1 · Qwen3-8B 接入简单融合算子

**任务**　从[案例 2](../../kernel_training/README.md)复用残差加法和 RMSNorm 的参考逻辑。首个目标是 [Qwen3DecoderLayer.post_attention_layernorm](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/qwen3.py#L231)，它接收显式 residual，适合核对双输出。[Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)给出 H=4096、ε=1e-6。

1. **确认入口。** 先用 eager 执行一轮 Prefill 和连续 Decode，在 [IR 提供者](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/kernels/ilu_ops.py#L54)与设备轨迹确认调用。记录 [IluPlatform 优先级](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/platforms/ilu_platform.py#L239)。如果走其它包装，按实际调用点接入。
2. **实现候选。** 用一个 Triton 或 CoreX C++ 内核完成逐行加法、FP32 平方和归约、归一化和乘权重。输出顺序为归一化结果、更新后残差。按原实现验证加法舍入时机、输入是否原地更新以及返回张量的别名。
3. **融入 vLLM。** 在插件开发副本的已命中提供者中加分支，首版仅接收连续 FP16、H=4096、同类型权重、无 variance_size 覆盖的残差路径。其它输入直接调用原实现。不要重复注册已有 provider 名。先验证 eager，再单独测部署所用图模式。
4. **对照。** 测 T=1、2、7、16、128、512、2048，加入零值、接近零的行、大幅值和非连续输入。后者验证回退。独立核对两个输出，避免只测生成文本。

**验收清单**

- [ ] [插件 IR 测试](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/kernels/core/test_ir_provider.py)通过，新增候选数值、别名和回退测试。记录支持形状下每个阶段至少一条真实设备调用证据。
- [ ] 固定 20 条短长提示、贪心解码，逐条比较原版和候选的首步 logits 与生成序列。遇到分歧，定位首次不同的 token 和对应层，区分近似并列与计算错误。
- [ ] 保存默认、候选、关闭开关恢复默认三次运行的启动参数，报告 TTFT、TPOT、输出 token/s、P95 与峰值显存。确认关闭后恢复原始调用路径。

## 阶段 2 · Qwen3-8B 自定义 FlashAttention-2 融合

**目标**　沿用阶段 1 的单卡模型、FP16 基线和固定提示集。实现因果 Prefill 前向内核，比较自研 FA2 与插件原后端。A 组设为 `off`，B 组计划使用 `fa2_prefill`，两组均使用原版 RMSNorm。首版不改 QKV 投影、RoPE、缓存格式和 Decode，不做反向传播。

### 从独立内核到变长批次

- [ ] 阅读仓库的 [Triton FA2 内核](../../../labs/triton/python/triton_playground/kernels/flash_attention_v2.py)和[测试](../../../labs/triton/tests/test_flash_attention_v2.py)。先验证目标 CoreX 环境能否编译分块矩阵乘和归约，再决定沿用 Triton 或用 CoreX C++ 实现。
- [ ] 以 TP=1 为基线，按实际配置核对 Q 为 `[T, 32, 128]`，K/V 为 `[T, 8, 128]`，T 为批内有效 token 总数。Q 头 h 读取 KV 头 `h // 4`，内核不复制 KV 头。输出形状与 Q 相同。
- [ ] 按请求、Q 头和 Q 行块并行。每个线程块遍历该请求的 K/V 块，融合 `scale × QKᵀ → causal mask → online softmax → PV`。以请求内位置判断因果关系，屏蔽尾块无效列，禁止跨请求读写。
- [ ] 用 FP32 保存每行最大值、指数和及未归一化输出。最大值更新时用 `exp(m_old - m_new)` 同步缩放旧分母和旧输出，再累加当前块贡献。跳过完全被屏蔽的块，最终做除法并写回 FP16。检查无全局 T×T 分数或概率缓冲区。

### 接入 vLLM 并验证缓存

- [ ] 在[非 DCP 的 Prefill 分支](https://github.com/Deep-Spark/vllm-iluvatar/blob/e4cf1cf048624bac6c2f923edb6333351c2fe370/vllm_iluvatar/v1/attention/backends/ilu_flash_attn.py#L1051-L1096)确认实际后端和元数据。保留 `reshape_and_cache_flash`，仅替换注意力计算。候选读取 `prefill_q/k/v` 与 `query_start_loc`，沿用 `self.scale`，写回 `prefill_out_slice`。原版继续使用分页缓存与 `block_table`。
- [ ] 仅当整批均为首次完整 Prefill、每个请求 Q 长度等于 KV 长度、标准因果掩码、非量化 KV 且形状和步长受支持时启用。用调度元数据判断，避免热路径同步拷回 GPU 数据。无法确认条件时走原版。覆盖前缀命中、分块续算、混合批次、纯 Decode、滑窗及多卡分支，记录回退原因。
- [ ] 单测覆盖长度 1、127、128、129、512、2048、4096 和混排批次。用小规模 FP32 显式注意力作数学参考，与原后端分别记录最大绝对误差和相对误差。改动一个请求的 K/V，检查其他请求输出不变。单 token 若被调度为 Decode，只计入回退验证。
- [ ] 沿用阶段 1 的 20 条提示，执行原版、候选、恢复原版三轮。核对 Prefill 输出、首步 logits 和连续多步 Decode logits。若生成分叉，固定后续输入 token 重放，排查缓存写入和误差传播。

**验收**　设备轨迹须显示完整 Prefill 命中候选、后续 Decode 仍走原版，关闭开关可恢复基线。预热后按长度和批量分别报告内核延迟、Prefill 总耗时、TTFT、TPOT 与峰值显存。单列回退请求，区分内核收益与整模收益。若长序列被分块，另建能容纳完整提示的测试批次验证命中。

## 阶段 3 · Qwen3.8-Flash-Next 改造四路门控残差

**任务**　将阶段 1 的单行归约扩展到四个残差分支。选定 [combine_and_mix](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/hyperconnection.py#L163) 中的 [hc_combine_norm](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/hc.py#L81)。现有 ixformer 已经提供融合算子，因此比较对象必须包含它。第一版不改 GDN、QSA 或 MoE。

| 张量 | 目标形状 | 语义 |
|---|---|---|
| residual | [T, 10240] | 4 个分支，各 2560 维 |
| block_output | [T, 2560] | 同一子层输出用于四路写入 |
| injection_logits | [T, 4] | 每个 token、每个分支各一个标量 |
| norm_weight | [10240] | 每路独立的 Gemma 风格权重 |
| hidden、xn | 各 [T, 10240] | 更新后的状态和归一化输出 |

1. **复现公式。** 以 [test_hc_ops.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/models/qwen4_exp/test_hc_ops.py#L24)为准。每路写入系数为 `2 × sigmoid(logit / 4)`。将加权子层输出加到残差，按目标 dtype 舍入后，每路单独沿 2560 维计算 RMSNorm，并乘 `1 + weight`。不能对整个 10240 维做一次归约。
2. **实现与比较。** 先做 BF16 每个程序块负责一个 token 的一个分支，再对照同一 token 多分支复用 block_output 的方案。测读写量、寄存器压力和临时空间。保留现有 ixformer 路径用于不支持的形状。
3. **集成。** 在 hc.py 的包装内部切换候选，沿真实 combine_and_mix 传递 hidden 与 xn。用真实配置构造轻量测试层，验证下一步投影消费的输入。只调用独立 kernel 不计作模型层接入。
4. **回归。** 覆盖 T=1、3、16、127、512，加入门控饱和、单分支异常幅值、分支置换和连续 8 次更新。分别检查状态与归一化输出的累计误差。

**验收清单**

- [ ] 以原测试的 ATOL=0.005、RTOL=0.015、RMSE=0.001 作为起点，按其实际检查逻辑跑原版和候选。单步与多步结果分表，记录误差扩大位置。
- [ ] 在插件层捕获候选调用和关闭开关后的 ixformer 调用。对比拆分参考、厂商融合、自研融合三组时延。
- [ ] 整模资源到位后补测 BF16 纯文本生成、分块 Prefill 和连续 Decode。独立报告整模结果，不据此宣称视觉路径已验证。

## 阶段 4 · DeepSeek-V4-Flash 改造稀疏注意力索引

**任务**　在原始 FP4/FP8 混合检查点的 [IluDeepseekV4Fp8Indexer.forward](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/fp8_attention.py#L334) 中，只替换 [Decode 分支的 dsa_update_topk_indices](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/deepseek_v4/fp8_attention.py#L449)。它从各请求有效范围内选择压缩 KV 候选。这里选的是注意力索引，专家 Top6 与词表采样均不改。

```text
压缩 KV 与 block table
    → 原有 FP8 MQA 打分
    → 本次改造：按行有效区间选择 Top512，写回预分配索引缓冲区
    → 原有全局索引转换、局部窗口合并与稀疏 Attention
```

1. **冻结接口。** 抓取 logits、每行起止元数据、topk_tokens、缓冲区形状、stride 和 dtype。用可手算的单调分数探明区间开闭、相对或绝对索引、排序、并列和空位约定。保留原始短上下文清空逻辑。独立核对逻辑索引到物理页的映射。
2. **写参考与原型。** 用 PyTorch 先在有效区间内选择最多 512 项，构造哨兵值验证未选择部分。GPU 版本先做短行单块选择；长行分段保留局部候选，再合并为每行全局 Top512。控制临时空间，避免每步主机同步和动态图分配。
3. **只接目标路径。** 限定压缩比 4 的 CSA Decode，先覆盖纯 Decode。保留 Prefill、混合批、HCA 和其它后端默认路径。按原接口写入指定切片，不能覆盖其它请求或上一段 Prefill 的有效行。
4. **做跨步验证。** 先跑长请求，再复用同一缓冲区运行不足 4 token 的请求，检查旧索引泄漏。加入批次重排、请求退出、非连续物理页、并列边界及长短混合。分别测有效候选数 0、1、511、512、513、4096 和更长区间，区分原 token 长度与压缩后长度。
5. **量化收益。** 同时测 TopK 自身、打分加 TopK、完整稀疏 Attention 三段耗时。若主要成本来自 FP8 打分或 KV 访问，记录下一轮优化点，不把它们并入本次改动。

**验收清单**

- [ ] 无并列时索引集合与参考完全一致；顺序按消费端契约验证。并列时核对分数阈值、有效数量、合法范围和下游结果。越界、重复有效索引、残留脏值均须为零。
- [ ] 用同一批 KV 对照默认与候选的最终注意力输出，保留索引差异样例和误差统计。若设备不支持目标 FP8 路径，明确标记仅完成离线索引单测。
- [ ] 真实插件索引器命中候选，非目标分支回退。补跑[插件 V4 注意力测试](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/tests/model_executor/models/test_ilu_deepseek_v4_fp8_attention_arch.py)。有足够资源后用原始 V4-Flash 权重补测长上下文服务。

## 统一验收和归档

**资源边界**　现有两张 32 GiB 卡先做 Qwen3-8B 单卡整模和后两项局部实验。后两款原始模型超出双卡全 GPU 常驻容量。单层实验只分配目标层权重、合成状态或脱敏张量，不要求先加载整个模型。阶段三、四的报告分别标明“算子通过”“插件层通过”“整模通过”或“待验证”。

**测量规则**　同卡、同权重、同输入、同精度、同并发、同图模式。建议单算子预热 20 次、测量 100 次、重复 3 轮，用设备事件或同步计时。整模基准另行固定输出长度与并发，报告成功请求数。性能跑数时关闭诊断计数。容差先由厂商原版对 FP32 参考校准并冻结，记录最大绝对误差、相对误差、RMSE 及 NaN/Inf。出现不可解释的精度退化立即回退。

**交付规则**　每阶段在本目录下按 `experiments/01_add_rms`、`02_fa2_prefill`、`03_hc_norm`、`04_csa_topk` 分别归档候选源码、插件补丁、启动与回退命令、测试、基准脚本和结果摘要。记录镜像摘要、源码版本、目标卡、实际调用点及未覆盖分支。正确性和调用证据齐全即可结束学习实验；只有业务指标改善且不引入精度或稳定性退化时，才建议启用候选实现。
