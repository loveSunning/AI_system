# 案例 7 · 天数智芯 GPU 算子与模型迁移

**优先级为三级，当前待实施。** [返回项目总览](../README.md) · [详细任务与验收清单](doc/operator-migration-plan.md)

在天数智芯 GPU 上依次改造三个 vLLM 算子。先用 Qwen3-8B 验证自定义算子能随真实请求执行和回退，再用 Qwen3.8-Flash-Next 验证多路残差融合，最后处理 DeepSeek-V4-Flash 的变长稀疏索引与缓存复用。每阶段只替换一个计算入口，保留厂商实现作为对照。

## 计划总览

| 里程碑 | 预计投入 | 目标 | 进入下一步前需要的证据 |
|---|---:|---|---|
| 环境准备 | 1–2 人日 | 固定 CoreX、vLLM、插件、权重与测试输入 | Qwen3-8B 在 7501 端口返回正确结果，原版基线可复现 |
| 第一阶段 | 3–5 人日 | Qwen3-8B · Fused Add RMSNorm | 整模 Prefill 和 Decode 均命中候选实现，双输出正确，可恢复原版 |
| 第二阶段 | 5–7 人日 | Qwen3.8-Flash-Next · HC Combine + Grouped Gemma RMSNorm | 真实插件层调用候选实现，四路残差和下一层输入通过单步、多步对照 |
| 第三阶段 | 8–12 人日 | DeepSeek-V4-Flash · CSA Decode TopK 索引更新 | 真实索引器命中候选，变长批次、缓存复用和下游注意力输出通过验证 |

预计共 **17–26 人日**，不含驱动升级、权重下载和等待集群的时间。按两张 32 GiB 卡规划，第一阶段做单卡整模验证。后两款原始模型超出双卡全 GPU 常驻容量，先用真实插件层和合成或脱敏张量验证，整模结果单独补测。若目标卡无法执行第三阶段所需的 FP8 路径，只能记录为离线单测通过。

## 开始前的检查

- [ ] 按[部署指南](doc/corex-5.0.1.md)核对卡型、驱动、可用显存和镜像摘要。计划使用 CoreX 5.0.1、vLLM 0.31.0 与配套插件。确认设备匹配镜像编译目标 `ivcore11`，记录 ixformer 版本和实际导入路径。
- [ ] 核实权重为 `Qwen/Qwen3-8B`，固定权重版本、tokenizer、聊天模板和生成参数。按[精度对照实验](doc/precision-support.md)建立 FP16 基线，在 ivcore11 上显式设置 `linear.native_backend=original`，避免 Linear 自动转为 INT8 干扰对比。
- [ ] 确认容器能读取实验代码。启动脚本默认挂载 AI_system，可将实验文件同步到宿主机 `$HOST_PROJECT_DIR/experiments/ilu_ops`，在容器内通过 `/workspace/AI_system/experiments/ilu_ops` 访问。
- [ ] 实现实验开关 `AI_SYSTEM_ILU_OP`，默认值为 `off`。三个阶段计划分别增加 `add_rms`、`hc_norm` 和 `csa_topk`。每次只启用一项，切换后重启 worker，避免重用旧计算图。

## 第一阶段 · Qwen3-8B 接入残差加法与 RMSNorm

**修改入口**　从 `post_attention_layernorm` 追踪到 [vLLM 插件 IR 提供者](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/kernels/ilu_ops.py#L54)，确认真实分发路径后接入 `add_rms`。先用 eager 模式验证，再检查部署使用的图模式。

1. 复用[案例 2](../kernel_training/README.md)的参考逻辑。首版处理连续 FP16 输入，隐藏维度 4096，ε 为 1e-6。融合残差加法、FP32 平方和归约、归一化与权重缩放。
2. 分别检查归一化输出、更新后的残差、原地写回和张量别名。用单 token、非整块行数、长输入和极值检查误差。非连续输入或不支持的类型走原实现。
3. 固定 20 条长短提示，使用贪心解码对比首步 logits 和生成序列。遇到差异时记录第一个不同的 token，定位对应层。

**验收**　保存 Prefill 和 Decode 各自的设备轨迹或调用记录，以及原版、候选、恢复原版三次运行的结果。报告内核延迟、首 token 延迟（TTFT）、每输出 token 耗时（TPOT）、输出 token/s、端到端 P95 和峰值显存。

## 第二阶段 · Qwen3.8-Flash-Next 融合四路门控残差

**修改入口**　沿 [GatedResidual.combine_and_mix](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/hyperconnection.py#L163) 进入 [hc_combine_norm](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/hc.py#L81)，用 `hc_norm` 切换候选与 ixformer 实现。保留 PLE 前独立调用的 `combine` 路径。

1. 将每个 token 的 10240 维残差视为 4 路、每路 2560 维。按每路门控系数 `2 × sigmoid(logit / 4)` 写入共享子层输出，按 BF16 舍入后逐路计算 RMSNorm，最后乘 `1 + weight`。
2. 对比每个程序块处理一个分支与多个分支复用子层输出的方案。检查访存量、寄存器压力、临时空间和执行时间。
3. 在真实插件层运行门控饱和、分支置换、单路异常幅值和连续 8 次更新。分别对照更新后的状态与归一化输出，检查下一层投影实际收到的输入。

**验收**　按[厂商 HC 测试](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/tests/models/qwen4_exp/test_hc_ops.py#L140)核对误差，提交单步与多步结果，以及拆分参考、厂商融合、自研融合三组耗时。资源到位后补测 BF16 纯文本生成、分块 Prefill 和连续 Decode，视觉输入另行验收。

## 第三阶段 · DeepSeek-V4-Flash 改造稀疏注意力索引

**修改入口**　用 `csa_topk` 替换 [IluDeepseekV4Fp8Indexer 的 Decode 索引更新](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/deepseek_v4/fp8_attention.py#L449)。首版仅处理压缩比为 4 的 CSA 纯 Decode，从每行有效区间选择最多 512 个压缩 KV 候选。MoE 专家路由和词表采样保持不变。

1. 保留原 FP8 打分与下游分页映射。用已知分数确定区间边界、索引基准、并列规则和空位标记。短行做单块选择，长行分段取候选再合并。
2. 验证有效候选数为 0、1、511、512、513 和 4096 时的行为。先跑长请求，再让不足 4 个 token 的短请求复用缓冲区，检查历史索引是否残留。覆盖批次重排、请求退出和非连续物理页。
3. 对照同一份 KV 的最终注意力输出。分别测 TopK、打分加 TopK 和完整稀疏 Attention 的耗时。确认 Prefill、混合批和 HCA 仍走原路径。

**验收**　无并列时索引集合与参考一致。并列时核对分数阈值、有效数量及下游输出。越界、有效索引重复和旧索引残留均为零。保留真实索引器命中与回退证据，集群可用后补测长上下文整模服务。

## 统一测量与交付

- **正确性**　使用相同输入的独立副本，先用厂商实现和 FP32 参考确定容差，再测试候选。保存最大绝对误差、相对误差、RMSE 和 NaN/Inf 统计。
- **性能**　固定卡型、权重、精度、形状、请求、并发和图模式。单算子建议预热 20 次、计时 100 次、重复 3 轮。采集调用证据与正式计时分开进行，整模沿用[案例 1 的指标口径](../runtime_training/README.md)。
- **归档**　各阶段分别在 `experiments/01_add_rms/`、`experiments/02_hc_norm/`、`experiments/03_csa_topk/` 保存源码、插件补丁、编译与回退命令、测试、设备轨迹及同卡 A/B 报告。
- **结论**　分开标记算子、插件层、整模三项验证状态。正确性和调用证据齐全即可完成相应学习实验。只有业务性能改善且精度与稳定性达标时，才建议默认启用。

## 配套文档

- [三阶段算子改造计划：Qwen3-8B → Qwen3.8-Flash-Next → DeepSeek-V4-Flash](doc/operator-migration-plan.md)
- [CoreX 5.0.1 镜像下载、容器启动与推理验证](doc/corex-5.0.1.md) · [启动脚本](script/run_corex_container.sh)
- [天数智芯推理软件栈，从 vLLM 请求到 GPU 执行](doc/software-stack.md)
- [vllm-iluvatar v0.31.0 插件架构、跨硬件适配与 Flash-Next 依赖导读](doc/plugin-architecture.md)
- [天数智芯 GPU 精度支持与 vLLM 选型](doc/precision-support.md)，含硬件与算子精度、权重转换、KV 缓存和同卡对照命令。
- [天数智芯 GPU 算子开发与 vLLM 接入指南](doc/iluvatar-operators.md)
- [Qwen3.8-Flash-Next、2.4T-A95B 与 DeepSeek-V4-Flash 兼容性分析](doc/model-compatibility.md)
- [天数智芯开发者文档](https://developer.iluvatar.com/docs)
