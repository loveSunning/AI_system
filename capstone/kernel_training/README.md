# 案例 2 · 自定义融合算子接入 vLLM

**优先级：一级 · NVIDIA 主线，核心项目。** 原项目编号 P2。第一个交付选 Qwen3 的 Residual Add + RMSNorm 前向。[返回项目总览](../README.md)

**当前进度。** 已有独立的 Triton RMSNorm、单测和 benchmark。融合 residual、vLLM 分派、GPU 调用证据和模型级 A/B 均待实现。[已有 kernel](../../labs/triton/python/triton_playground/kernels/rms_norm.py) · [测试](../../labs/triton/tests/test_rms_norm.py) · [微基准](../../labs/triton/scripts/bench_rms_norm.py)

## 项目内容与技术

一行 token 的理想计算为 `s = x + residual`、`y = weight * s * rsqrt(mean(s²) + eps)`，需要返回归一化结果和更新后的 residual。固定累加精度、舍入位置、输出 dtype 与原地更新语义。用 CUDA C++ 或 Triton 实现行归约和融合读写，通过 PyTorch dispatcher 接入 vLLM。vLLM 0.14.1 已提供默认融合实现，性能对照以实际启用的默认路径为准。[官方融合入口](https://github.com/vllm-project/vllm/blob/v0.14.1/vllm/model_executor/layers/layernorm.py#L32-L50) · [仓库 PyTorch 接入位置](../../integrations/pytorch/README.md)

## 完成步骤

1. 从案例 1 的 BF16 服务取真实 hidden size、epsilon、dtype 及 prefill/decode 的 token 行数。保存一组固定输入，构建 PyTorch 分步参考和 vLLM 默认算子两条对照。
2. 实现前向融合。对小 batch decode、长 prefill、尾部处理和支持的布局核对双输出；按 dtype 定好容差，记录最大绝对误差、相对误差和失败样例。
3. 在 vLLM 的残差归一化分支注册或调用自定义实现，保留开关和默认回退。声明被修改的张量，按目标执行模式验证 eager、compile 或 CUDA Graph。用 trace 确认开关前后的实际 kernel。
4. 在同卡、同输入上交替测分步参考、默认融合和自定义融合的热态 kernel 延迟。再用案例 1 的同批请求测默认与自定义路径的 TTFT、TPOT、吞吐和输出一致性，说明哪些 shape 值得切换。[服务压测入口](../runtime_training/README.md)

**验收与交付。** 交付 kernel 与注册补丁、开关和回退用法、双输出正确性表、调用 trace、逐 shape 微基准及服务 A/B。推理侧扩展可选 FlashInfer paged decode，重点测变长页表、页边界以及 plan/run 各自耗时。

## 原 P2 任务与当前取舍

下表保留原任务 ID。当前先做 P2-04 的第一个推理算子和 P2-06 的推理验证，之后再选 FlashInfer 或第二个算子。反向、Liger、Transformer Engine 训练和 autograd 扩展延后。[原周计划](../../docs/learning-plan-w29-w52.md)

| 任务ID | 周次 | 实施任务 | 具体步骤 | 交付物 | 验收标准 | 资源与依赖 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2-01 | W33 | 继承FA2成果 | 整理已有FA2 forward/backward、CuTe layout、copy/MMA笔记，复用真实shape | FA2数据流与shape表 | 解释delta/dQ/dK/dV；不重复原28周内容 | 依赖P1模型配置 | 未开始 |
| P2-02 | W33 | FlashInfer Prefill | 对齐SDPA/FA2的mask、scale、dtype、GQA；分别测plan/run | prefill_bench.csv | 多shape输出误差通过，阈值和误差均记录 | 4090支持的后端 | 未开始 |
| P2-03 | W34 | Paged Decode | 构造变长page table；测试page_size、batch、长度与Graph开关 | decode_bench.csv、页表图 | 3种长度×2种batch；页边界正确 | 不含JIT/plan时间的热测和冷启动分报 | 未开始 |
| P2-04 | W37 | 两个custom op | 复用RMSNorm与RoPE或SwiGLU；封装dispatcher/fake/autograd；检查compile | 可安装包、单测 | 至少2个算子测评、1个模型集成；回退路径可用 | 浮点容差按dtype/参考实现预设 | 未开始 |
| P2-05 | W38 | Liger前反向对照 | 阅读融合交叉熵/RMSNorm；原生与Liger开关A/B，固定有效batch | loss/梯度日志、step/显存CSV | 梯度/loss不超约定容差；解释内存收益来源 | 8B单卡QLoRA短序列；不足先小block | 未开始 |
| P2-06 | W40 | 端到端收益 | 接入P3训练或推理，分别报告kernel与模型性能 | Project2_Report、补丁 | 功能回归通过；收益小/负收益也给出原因 | 不要求超过官方kernel | 未开始 |
| P2-07 | W42 | TE训练扩展 | 独立小Transformer block；BF16/FP8 recipe对照，保存amax/误差信息 | TE实验记录 | 运行100 step且loss有限；恢复/数值对照 | 先验证Ada与版本兼容；失败保留复现，不强制宣称FP8加速 | 未开始 |
