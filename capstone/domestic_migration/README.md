# 案例 5 · 昇腾 Ascend C 算子迁移

**优先级：二级 · 国产迁移首选。** 原项目编号 P4。复用[案例 2 的融合算子](../kernel_training/README.md)和[案例 1 的服务负载](../runtime_training/README.md)。当前为规划阶段，目录内尚无 Ascend C 实现或 NPU 实测结果。[返回项目总览](../README.md)

## 项目内容与技术

在昇腾 NPU 上实现 Residual Add + RMSNorm 前向并接入 Qwen3-8B。迁移的重点是保持双输出、精度和更新语义，重新设计适合目标芯片的分核、tiling、片上缓冲与数据搬运。使用目标卡匹配的 CANN、Ascend C、推理框架和 profiler。先通过框架默认路径建立服务基线。[Ascend C 官方算子开发示例](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_map_10_0006.html)

## 完成步骤

1. 确认实际卡型、可用显存、驱动、CANN 及框架版本。在真机运行原生 Qwen3-8B，记录权重、精度、模板和一次生成结果。保存默认归一化路径的 profile 和同机服务基线。
2. 重放案例 2 的输入、epsilon、dtype 和参考双输出。按 token 行与 hidden 维度确定分核、缓冲预算和尾块策略，完成 host 侧 tiling 与 device 侧 kernel，记录每种切分适用的 shape。
3. 在目标设备逐项校验归一化结果和更新后的 residual，记录最大误差与容差。注册自定义算子，以开关接入模型，用 profile 核实实际执行位置、搬运和发生回退的输入。
4. 同一张昇腾卡上切换默认和迁移实现，固定请求、精度和批次，分别测 kernel 延迟、服务 TTFT、TPOT、吞吐与显存。选一个受 tiling 或搬运影响的 shape 调整后复测。

**验收与交付。** 提交真机环境、模型启动入口、算子与 tiling 代码、双输出误差表、执行 trace 和同卡 A/B 报告。跨平台对照注明卡型、精度及框架差异。仅有小模型或单算子结果时按对应阶段归档，完整目标仍是 Qwen3-8B 接入。

## 原 P4 任务与当前取舍

下表保存原始迁移计划。当前将 P4-05 的算子迁移提升为核心交付；天数卡已拆成独立的[案例 7](../iluvatar_migration/README.md)。旧周次用于追溯。[原周计划](../../docs/learning-plan-w29-w52.md)

| 任务ID | 周次 | 实施任务 | 具体步骤 | 交付物 | 验收标准 | 资源与依赖 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4-01 | W45 | 确认一个平台 | 优先可获得Ascend；有海光/天数等资源可替换；核查模型/精度支持 | 资源与兼容矩阵 | 真实设备账号/时段可用并完成smoke test | 第二平台P2；不预设所有卡都支持 | 未开始 |
| P4-02 | W46 | 部署基线 | 使用厂商适配runtime；锁定driver/SDK/框架；运行固定请求 | 启动脚本、生成日志 | 真实卡Qwen3-8B生成成功 | 降到小模型只能记准备实验，不能替代P4主验收 | 未开始 |
| P4-03 | W46 | 质量与接口 | 同tokenizer/template/thinking/精度，复用客户端和留出集 | quality和API兼容记录 | 质量门槛明确；不一致项逐一解释 | 不支持同量化则分组比较 | 未开始 |
| P4-04 | W47 | 基准与Profiler | 相同prompt/output/并发；分析fallback、搬运、KV/调度热点 | 跨平台CSV、设备profile | TTFT/TPOT/吞吐/显存及3个热点可追溯 | 卡型/卡数不同不能解释为纯软件差异 | 未开始 |
| P4-05 | W48 | 优化一项瓶颈 | 优先调runtime/KV/batch；有余力做简单RMSNorm算子 | A/B补丁、回退配置 | 同负载复测且正确；说明迁移成本 | 不强制重新实现FA2或完整编译器 | 未开始 |
| P4-06 | W48/W50 | 迁移报告 | 比较runtime、kernel、SDK、量化、通信、profiler、部署、显存、质量、成本 | Project4_Report、演示 | 至少一个国产平台成功；10维映射和复现步骤齐全 | 无硬件标待验证并延期；求职不等待P4 | 未开始 |
