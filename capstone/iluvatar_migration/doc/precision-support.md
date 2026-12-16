# 天数智芯 GPU 精度支持与 vLLM 选型

[案例 7](../README.md) · [CoreX 5.0.1 环境](corex-5.0.1.md) · [模型兼容性](model-compatibility.md) · [四阶段实验](operator-migration-plan.md)

**先确认卡型，再选择精度。** 现有环境只知道是两张 32 GiB 卡，不能据此认定型号。已选 Docker 镜像的编译目标为 ivcore11，仍须与物理卡核对。本文以 2026-12-14 核对的 [vllm-iluvatar v0.31.0 正式标签](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/README.md) 为准，分析对象是大模型推理。旧版 CoreX 4.x、FlagOS、训练框架和更新的 main 分支需要各自核验。以下结果来自规格与源码，尚无目标卡实测。

## 1. 选型结论

| 使用目的 | 建议从哪里开始 | 为什么 |
|---|---|---|
| Qwen3-8B 算子改造 | 原始非量化权重，指定 FP16 或 BF16，ivcore11 上显式设 Linear 为 `original` | 该插件默认可能把符合条件的 Linear 转为 INT8。测 RMSNorm 或 FA2 时要把其余计算固定 |
| ivcore11 提升吞吐、减小权重 | 先测 W8A8 INT8，再按模型尝试 W4A8 或 W4A16 | 有专用整数计算与转换路径。少占显存和降低延迟要分别测量 |
| ivcore30 加载 FP8 或 MXFP4 模型 | 先验证 FP8 Linear 和 IxMM FP4FP8 专家后端，再比较整数方案 | 这些后端有明确的架构选择逻辑，仍受权重格式和分片形状限制 |
| 长上下文或高并发 | 先看 KV 占比。普通 Full Attention 可先试 KINT8，具备代表性校准数据再试 KVINT8 | 权重量化不会自动改变 KV 精度。QSA、MLA、V4 稀疏 Attention 各有自己的约束 |

### “支持”需要区分五项

1. **硬件**是否有相应的数据通路或矩阵指令。产品规格能证明公开能力，不能证明某个框架已调用。
2. **模型文件**保存什么格式，是否带 scale、zero point、分组和打包规则。
3. **加载后**权重是否被重排、转换或重新量化，实际驻留格式是什么。
4. **执行时**矩阵输入、激活、累加、输出分别是什么精度。W4A8 只说明权重和激活位宽，不说明一定用哪条指令，也未规定累加类型。
5. **缓存与状态**如何保存 KV、索引和递推状态。它们可以与矩阵乘法采用不同精度。

例如，ivcore11 上可以出现 **FP8 文件 → 加载时转 INT8 → W8A8 Linear → BF16 输出 → BF16 KV** 的组合。能读取 FP8 权重不能证明使用了 FP8 矩阵指令。

## 2. 按硬件和数据类型看支持范围

### 产品公开规格与软件证据

| 产品 | 可确认范围 | 不能据此推断 |
|---|---|---|
| [智铠 100 · MR-V100](https://www.iluvatar.com/productDetails?fullCode=cpjs-yj-tlxltt-zk100) | 厂商列出 32 GB HBM2E、FP32、FP16、INT8 混合推理 | 官网列举未覆盖的 BF16、INT4、FP8、FP4 要按具体 SKU 与 SDK 核实。不能因显存相同就套用天垓 150 的插件矩阵 |
| [天垓 100 · BI-V100](https://www.iluvatar.com/serias?fullCode=cpjs-yj-xlxl) | 厂商列出 FP32、FP16 和 INT32/16/8 | 整数数据类型支持不等于每种低比特推理格式都可用。BI-V100 与 MR-V100 是不同产品 |
| [天垓 150 · BI-V150](https://moark.com/docs/compute/clusters_gpu/iluvatar/iluvatar_BI-V150_gpu) | 平台资料列出 FP32、FP16、BF16、INT8 及 INT4 推理。插件[设计说明](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/docs/design/1-fp8-linear-compute-and-weight-layout.md#L20)以 150 对应 ivcore11 | 即使其它库提供某类 FP8 接口，该版本 vLLM 的标准 FP8 Linear 仍会转 INT8 |
| [天垓 300](https://www.ciie.org/hall/f/exhibition-hall/exhibits/3b955eb1a0a34f0bbec2a2784d2dacc3/view) | 产品展页列出 FP4/FP8，插件以 300 对应 ivcore30，提供 FP8 Linear 与 FP4FP8 专家路径 | 不能把某种 FP4 支持推广到任意 NVFP4、MXFP4 或 INT4 文件。不能直接复用 ivcore11 编译扩展 |

### 精度速查

| 精度 | 常见作用 | 本项目的判断 |
|---|---|---|
| FP64 | 高精度数值验证、科学计算 | 未确认各 SKU 的 FP64 硬件吞吐，不列为这三个模型的 vLLM 推理基线。可在 CPU 做小规模高精度参考 |
| FP32 | 数值参考、归约、部分 scale 与状态 | 用于误差对照和敏感计算。不能从个别 FP32 张量推断整模可全 FP32 高效执行 |
| TF32 | 某些平台对 FP32 矩阵计算采用的内部模式 | 本次未找到对应卡型及插件的可靠启用证据。不要根据 CUDA 兼容 API 推断 TF32 可用 |
| FP16 | 16 位浮点，尾数精度高于 BF16，动态范围较小 | 优先用于现有 FP16 基线；模型含超过 FP16 有限范围的值时需检查溢出 |
| BF16 | 16 位浮点，指数范围接近 FP32 | 在支持的卡上适合作为大模型基线。Flash-Next 的 QSA 要求 BF16，不能直接降成 FP16 |
| FP8、MXFP8 | 8 位浮点及微缩放格式 | 分开核对 E4M3、E5M2、分块尺度和 MX 元数据。插件支持特定路径，没有所有编码可互换的保证 |
| INT8 | W8A8、部分注意力及 KV 量化 | ivcore11 的重要执行路径。常见方式是权重逐输出通道、激活逐 token 动态量化 |
| INT4 | W4A8 或 W4A16 权重 | 常见为打包存储，实际运算可能伴随解包与反量化。AWQ、GPTQ 是量化方案，不能仅凭文件名确定内核 |
| FP4、MXFP4 | 浮点专家权重及其分组尺度 | 常见于 DeepSeek-V4-Flash 专家。ivcore11 可以走转换后的 W4A8，ivcore30 有 IxMM FP4FP8。FP4 与 INT4 数值编码不同 |
| INT16 / INT32、布尔、索引类型 | 计数、索引、掩码、部分累加 | 应按算子 ABI 保留。例如专家 ID 不能随模型权重一起转成低精度浮点 |
| INT2 / INT3、其它超低位格式 | 特定压缩方案 | 未核实当前三模型在本插件的完整执行路径，不列为已支持，也不据此断定硬件绝对不支持 |

## 3. vLLM 实际选择什么精度

### 3.1 Linear 与 MoE 分开选择

| 权重来源或模块 | ivcore11（150 路径） | ivcore30（300 路径） |
|---|---|---|
| 原始 FP16/BF16 Linear | 满足自动策略时默认 W8A8；`native_backend=original` 保留所选 dtype。直接读取权重的 kv_b_proj、wo_a 等有例外 | 不触发这套 ivcore11 自动转换，按模型及其余后端配置选择 |
| 原始 FP16/BF16 路由专家 | 自动策略命中时转 W4A8。设置 `moe.mode=original` 保留原始专家权重 | 不套用 ivcore11 原始权重策略。检查 W16A16 或模型指定路径 |
| 标准 block-FP8 Linear | 默认转 W8A8 INT8，显式指定 `fp8_backend=fp8` 会报错 | 默认 FP8；可显式选 `w8a8_int8`，需满足转换条件 |
| MXFP8 Linear | 有 MXFP8 → INT8 转换入口 | 交给相应 ModelOpt / IluMxfp8LinearKernel 路径 |
| 进入四位专家选择器的兼容权重 | 默认 `ixinfer_w4a8_nn_v2`，其它候选含 TN v2、NN v1、IxMM W4A8 NN | 默认 `ixmm_fp4fp8`，可选 `ixmm_w4a8_nn` |
| AWQ、GPTQ、Compressed-Tensors | 按 checkpoint 分组、位宽、激活类型、布局和层匹配规则分发 | 同样逐层核对，不能假设兼容所有由其它 GPU 预打包的权重 |

**源码依据**　[平台注入量化配置](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/platforms/ilu_platform.py#L475) → [原始权重准入与例外](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/configs/native.py#L45) → [Linear 与 MoE 选择器](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/config/ilu_compute.py#L31)。另见 [MXFP8 Linear](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/backends/mxfp8/linear.py#L158)、[压缩权重接入指南](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/docs/guides/6-how-to-use-and-provide-iluvatar-extend-compress-tensors.md#L47)和 [MoE 验证矩阵](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/docs/design/2-moe-compute-and-weight-layout.md#L408)。

- 自动策略要求 ivcore11、FP16/BF16、无现成量化配置、未显式设置 ilu_quant，且不属于源码排除的预分片加载方式。已量化模型要走其自己的配置。
- `ilu_compute` 选择执行偏好，`ilu_quant` 是另一套显式量化配置。`linear.native_backend` 控制原始模型，`linear.fp8_backend` 控制相应 FP8 来源，两者不能混用来恢复原始权重。
- 专家后端还受 TP 分片后 K/N 对齐、门控激活、bias、专家放置和通信模式限制。例如 150 上的 `ixmm_w4a8_nn` 与 `ixinfer_w4a8_nn_v1` 不支持 BatchedExperts。可加载并完成单请求不代表所有 EP 模式都通过。

### 3.2 KV Cache、Attention 与状态

**ivcore11 的明确限制**　该标签的 [static_scaled_fp8_quant](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/csrc/community/cache_kernels.cu#L324) 和 [reshape_and_cache_fp8](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/csrc/community/cache_kernels.cu#L383) 在缺少 ivcore30 专用编译功能时会直接报错。即使能在 `torch.ops._C` 查到这两个名字，仍不能用它们在 ivcore11 上执行 FP8 量化和缓存写入。这一结论限定在两个具体入口。

| 路径 | 实际类型 | 限制 |
|---|---|---|
| Full Attention 默认 | 通常与模型计算 dtype 对应的 K/V | 先建立未启用 KV 量化的对照 |
| KINT8 | Q/K 动态 INT8，V 保留原类型 | 不需 V 校准。相对 16 位 K/V，主体约 75% |
| KVINT8 | Q/K 动态 INT8，V 静态 INT8 | 要求模型匹配的 V scale 文件和代表性校准数据。主体约 50%，采集 scale 时 PP=1 |
| 通用 IluMLAImpl | 有 INT8 Q 和压缩 KV 路径 | 该实现拒绝 FP8 KV，以及 DCP>1 同时使用 INT8 MLA |
| Flash-Next QSA | BF16 Q/K/V 和 BF16 主缓存 | 当前专用后端拒绝 KV 量化。FP8 Linear 示例不能证明 QSA 也使用 FP8 |
| DeepSeek-V4-Flash 专用 FP8 Attention | 使用 fp8_ds_mla、E4M3 与索引 scale 等专用布局 | 部分大块 Prefill 解量化后走 BF16 稀疏计算。不能套用通用 MLA 的 FP8 禁用结论 |

插件的 Full Attention INT8 路径要求无滑窗、无 ALiBi、无 attention sinks，且 PCP、DCP 均为 1。参考 [KV 量化指南](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/docs/guides/4-how-to-use-iluvatar-optimized-kv-quant.md#L81)、[通用 MLA](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/v1/attention/backends/mla/ilu_mla.py#L352)、[QSA](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/attention.py#L240)和 [V4 专用实现](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/deepseek_v4/fp8_attention.py#L2)。

## 4. 显存能省多少

权重主体的理想占用为参数量 × 位宽 ÷ 8。按 80 亿参数估算，16、8、4 位分别约 14.90、7.45、3.73 GiB。实际还包括未量化层、scale、零点、padding、临时转换权重、图和工作区。MoE 的总权重按驻留专家计算，不能只算每 token 激活的专家。两张独立服务卡的显存也不能直接相加。

以 [Qwen3-8B 官方配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 的 36 层、8 个 KV 头、头维 128 为例。单卡、无前缀共享、按有效 token 计，16 位 K/V 每 token 占 `36 × 8 × 128 × 2 × 2 = 147456` 字节，即 144 KiB。这里使用 KV 头数，不是 Q 头数。

| 每条序列已缓存的 token | 16 位 K/V | KINT8 主体 | KVINT8 主体 |
|---:|---:|---:|---:|
| 4,096 | 576 MiB | 432 MiB | 288 MiB |
| 8,192 | 1,152 MiB | 864 MiB | 576 MiB |
| 32,768 | 4,608 MiB | 3,456 MiB | 2,304 MiB |

表中未计 scale 和块对齐。对独立序列按有效长度求和；TP 时按各卡实际 KV 头数重算。vLLM 可能将节省的空间用于更多缓存块，进程总显存不一定下降。建议同时记录可用 KV 块数、最大并发和请求延迟。GDN 递推状态、QSA 和 V4 压缩缓存不能套用这张表。

## 5. 在目标卡上核实

### 5.1 检测卡型与基础矩阵计算

按[部署指南](corex-5.0.1.md)进入容器，在空闲卡上执行。以下检测将设备矩阵乘与 CPU 参考比较。这里的 FP32 结果也不证明内部每条指令的精度。

```bash
/usr/local/corex/bin/ixsmi
python3 - <<'PY'
from importlib.metadata import version
import torch
import vllm_iluvatar._C
from vllm_iluvatar.ilu_util.arch import cuda_arch

for pkg in ("torch", "vllm", "vllm-iluvatar", "ixformer"):
    print(pkg, version(pkg))
assert torch.cuda.is_available(), "GPU unavailable"
target = torch.ops._C.compiled_cuda_arch()
actual = cuda_arch()
print("extension", target, "runtime", actual)
if not actual or target != actual:
    raise SystemExit("Confirm the extension target and device architecture first")
torch.manual_seed(42)
a = torch.randn(128, 256) / 16
b = torch.randn(256, 128)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x, y = a.to(dtype), b.to(dtype)
        ref = (x.double() @ y.double()).float()
        try:
            z = (x.to(f"cuda:{i}") @ y.to(f"cuda:{i}")).float().cpu()
            print(dtype, "finite", bool(z.isfinite().all()),
                  "max_abs", (z-ref).abs().max().item(),
                  "rmse", (z-ref).square().mean().sqrt().item())
        except RuntimeError as exc:
            print(dtype, "failed", str(exc))
PY
```

测试覆盖所列形状、数据分布和浮点 API。INT8、INT4、FP8、FP4 应走目标量化方法和 scale 约定测试。创建一个低精度张量或用普通整数矩阵乘无法证明 vLLM 的量化 kernel 已命中。若镜像缺少上述插件接口，先核实版本，不要直接推断卡不支持该精度。

### 5.2 Qwen3-8B 的同卡 A/B

适用于已确认 ivcore11、目标 GPU 空闲、原始非量化 Qwen3-8B、插件实现与此标签一致的环境。先停止占用 7501 的同名实验服务。容器内运行下列 Bash，默认只在容器回环地址监听；在同一容器另开终端发请求。每次 Ctrl+C 停止当前服务后再运行下一组。

```bash
MODEL=/workspace/AI_system/models/Qwen3-8B
unset VLLM_ILU_FLASH_ATTN_QUANT_TYPE VLLM_ILU_FLASH_ATTN_V_SCALE_PATH VLLM_ILU_MLA_ATTN_QUANT_TYPE
ORIGINAL='{"ilu_compute":{"schema_version":1,"linear":{"native_backend":"original"}}}'
INT8='{"ilu_compute":{"schema_version":1,"linear":{"native_backend":"w8a8_int8"}}}'
serve_precision() {
  CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
    --host 127.0.0.1 --port 7501 --served-model-name qwen3-8b \
    --dtype "$1" --additional-config "$2" --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 1 --enforce-eager
}
# A：保留原始 Linear 的 FP16 执行
serve_precision float16 "$ORIGINAL"
```

```bash
# B：只改变浮点 dtype。先确认卡与模型后端支持 BF16
serve_precision bfloat16 "$ORIGINAL"
```

```bash
# C：与 A 相比，只替换适用的 Linear
serve_precision float16 "$INT8"
```

```bash
# D：与 A 相比，只更改 Attention 的量化配置
VLLM_ILU_FLASH_ATTN_QUANT_TYPE=KINT8 serve_precision float16 "$ORIGINAL"
```

在另一个容器终端执行功能检查。一次问答只能检查接口是否可用。

```bash
curl -fsS http://127.0.0.1:7501/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"计算 17 乘 19，只输出结果。"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

**如何判断实际命中**　查启动日志中的 `ivcore11 native Linear compute: w8a8_int8`，再选取 q_proj 或其融合后的 qkv_proj、down_proj，在 worker 中记录实际 quant_method、加载后权重 dtype、scale 形状与设备 kernel 名。仅凭日志未出现不能证明原精度生效。原始 MoE 模型还要独立核查 `moe.mode`，Flash-Next 还应检查 PLE。不要将 Qwen3-8B 的命令直接搬到其它模型。

### 5.3 四阶段项目的精度验收

| 阶段 | 固定项 | 验收重点 |
|---|---|---|
| Qwen3-8B · Add RMSNorm | 首先固定 A 组；若有条件单做 B 组 | Fused Add RMSNorm 的 FP32 归约、残差舍入和两路输出。改算子的 A/B 中不要同时更换 Linear 精度 |
| Qwen3-8B · FA2 Prefill | FP16 Q/K/V 和输出，非量化 KV 缓存，固定 Linear 与原版 RMSNorm | FP32 维护在线 Softmax 的行最大值、归一化分母和输出累加值。对照变长因果注意力输出及后续 Decode logits |
| Qwen3.8-Flash-Next | BF16 HC 与 QSA，单独记录 PLE、MoE、GDN 状态和门控精度 | 对照四路残差和分组归一化，验证连续更新误差。不要把 [FP8 量化示例](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/examples/iluvatar-runtime-quant/Qwen/Qwen3.8-Flash-Next/fp8-inline.yaml)当作全网 FP8 |
| DeepSeek-V4-Flash | [官方权重](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)为 FP4 专家和 FP8 混合。先查 [V4 量化分发](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/configs/deepseek/v4_fp8.py#L116)，区分原始文件、转换后专家和 Attention 路径 | 只有确认真实 FP8 索引器可用后，才能对其 Decode TopK 做端到端验收。否则先离线对照 logits、合法索引与下游结果，并标记设备路径待验证 |

**结果记录**　每组固定权重 revision、输入集、采样策略、并发和图模式。记录设备与扩展架构、驱动和包版本、加载后布局、量化粒度、KV 块数、最大绝对误差、RMSE、任务正确率、TTFT、TPOT、吞吐量及峰值显存。不同精度先比较同一输入的输出质量，再比较性能。未在目标机验证的组合一律保留“待验证”标记。
