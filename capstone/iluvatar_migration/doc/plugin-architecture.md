# vllm-iluvatar v0.31.0 插件架构与 Flash-Next 依赖导读

[返回案例 7](../README.md) · [从请求到 GPU](software-stack.md) · [精度选择](precision-support.md) · [四阶段改造任务](operator-migration-plan.md)

按 [v0.31.0 标签](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar)（提交 `4abbacc7`）阅读，配合上游 vLLM 0.31.0。核对日期 2026-12-14。本文讨论源码中的分发条件，实际镜像仍需以导入路径、启动配置和设备轨迹核对。

**最重要的依赖边界**　`models/qwen4_exp` 存放 Flash-Next 的模型专用代码。它借用上游 vLLM 的模型基类和执行器，复用本插件的通用算子与量化后端，直接调用外部 ixformer。只复制该目录不能独立运行模型，也拿不到所有设备内核源码。

## 1. 独立插件怎样改变 vLLM

Out-of-tree（OOT）指适配代码在 vLLM 主仓库外单独维护和发布。插件安装后被 **vLLM 进程导入**，与模型共享张量、设备流和进程内对象。它没有增加一层网络转发。标准请求、调度、模型接口可以复用，硬件差异集中在平台、算子、执行器和通信边界。

```mermaid
flowchart TD
 A["vllm serve / 离线 LLM"] --> B["vLLM 插件发现"]
 B --> C["平台入口 register_platform"]
 B --> D["通用入口 register_general"]
 C --> E["IluPlatform · 环境 / 后端 / IR 优先级"]
 D --> F["补丁 → OOT 注册 → KV 连接器注册"]
 E --> G["Worker / Runner / Attention 元数据"]
 F --> H["配置解析 / ModelRegistry / 算子覆盖"]
 G --> I["Qwen4ExpDecoderLayer.forward"]
 H --> I
 I --> J["模型专用 HC / QSA / PLE"]
 I --> K["通用 GDN / FusedMoE / Linear"]
 J --> L["ixformer / PyTorch / 设备内核"]
 K --> L
```

图中两个入口是职责划分，不保证每个子进程都以相同顺序调用。模型检查子进程可能先加载通用插件。独立插件需要在多个进程中正确初始化，且重复注册要有保护。

### 启动期的两个入口

[pyproject.toml](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/pyproject.toml#L14)声明两个 Python entry point。上游通过[插件加载器](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/plugins/__init__.py)发现它们，[平台解析器](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/platforms/__init__.py#L214)在内置平台和外部平台间做选择。

| 入口 | v0.31.0 实际工作 | 对开发者的意义 |
|---|---|---|
| [register_platform](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/__init__.py#L117) | 检查 ixformer，安排子进程兼容处理，注入环境变量读取器，注册 Attention 后端和导入钩子，返回 IluPlatform 类路径 | 在依赖首次导入前处理兼容问题。这个版本在入口启用但缺失 ixformer 时抛错 |
| [register_general](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/__init__.py#L161) | 安装通用补丁、检查必要绑定、执行 OOT 注册，再注册 KV 传输连接器 | 补丁先于依赖它的模型及算子模块导入。把同名 Python 文件复制到插件里不会自动替换上游类 |

### 四种接入机制

针对量化 Linear，另见[三种注册方式与 W4A16 实验](linear-gemm-registration.md)。它从 Method、候选实现和 PyTorch 算子三个具体入口解释 GEMM 如何被选中。

| 机制 | 做了什么 | 典型例子 |
|---|---|---|
| 官方平台、模型和后端注册 | 以类路径或注册表指定实现 | [IluPlatform](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/platforms/ilu_platform.py) 继承 CudaPlatform；[模型注册](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L1195)把 checkpoint 架构名指向插件类 |
| CustomOp 覆盖与 IR 提供者 | 前者替换类实现，后者按参数、平台和优先级选函数 | [GDN OOT](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/mamba/gdn/ilu_qwen_gdn_linear_attn.py#L77)、[归一化 IR](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/kernels/ilu_ops.py) |
| PyTorch 设备扩展或直接调库 | 编译扩展注册 schema 和设备实现，或直接调用 ixformer 的 Python API | [C++ 绑定](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/csrc/torch_bindings.cpp)、[HC 调库](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/hc.py#L97)。第二种调用无需经过插件自己的 _C.so |
| 导入兼容与运行时补丁 | 拦截导入、补足模块或将已绑定的符号换为厂商子类 | [导入钩子](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/ilu_patch/import_hook.py)、[MoERunner 替换](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/ilu_patch/general_patches/patch_fused_moe_layer.py#L55) |

**工程取舍**　插件减少了长期维护整份 vLLM 分支的工作。上游内部类、函数参数、导入时机及 KV 布局仍可能变化，尤其影响最后一种接入。升级时先看入口和签名检查，再回归模型数值、图重放和多卡路径。插件独立发布不表示可跨任意 vLLM 版本混装。

## 2. 按职责读项目目录

| 路径 | 阅读重点 |
|---|---|
| [__init__.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/__init__.py)、[envs.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/envs.py)、ilu_logger.py、version.py | 插件入口、环境开关、日志与版本。排查“为什么没启用”先读这里 |
| [platforms/](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/platforms/ilu_platform.py) | 平台识别、Worker 选择、通信器、Attention 后端、缓存块约束和 IR 默认优先级 |
| [ilu_register/](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/ilu_register/__init__.py#L44) | 列出参与扫描的算子包和模型包。导入触发算子装饰器，模型模块另调用 register_model。还有推理内容解析器、加载器注册及签名验证。扫描会跳过子包，新增多文件模型要显式列入包名单 |
| [ilu_patch/](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/ilu_patch/__init__.py) | 早期 import shim 和后期 general patches。查通用模型为何调用厂商 MoE 时不能跳过这一层 |
| [config/](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/config/ilu_compute.py)、[ilu_util/](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/ilu_util/arch.py) | 计算偏好、架构识别及公共检查。这里的 compute 配置与模型目录的网络结构 config 作用不同 |
| [model_executor/models/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/model_executor/models)、[models/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/models) | 前者通常对上游模型做局部覆盖，后者容纳复杂的多文件适配。两者都可由模型注册器接入 |
| [model_executor/layers/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/model_executor/layers) | GDN、MoE、量化方法、旋转位置编码等共享实现，常跨模型复用 |
| [kernels/](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/kernels/ilu_ops.py)、[_custom_ops.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/_custom_ops.py) | 前者提供 vLLM IR 实现，后者提供 Python 算子包装和兼容函数。两者都可能调用外部库 |
| [v1/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/v1) | Worker、GPU Model Runner、Attention、采样、KV 卸载等。处理批次、状态和设备端缓存的生命周期 |
| [distributed/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/distributed) | 进程组、设备通信与 KV 传输。TP/EP 激活交换和分离式部署的 KV 传输用途不同 |
| [lora/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/lora)、[reasoning/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/reasoning)、[third_party/](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/vllm_iluvatar/third_party) | 分别包含 Punica 包装、推理内容解析器、随插件维护的 Flash Linear Attention 相关实现。并非每个模型都用全部模块 |
| Python 包之外 | 同仓库还有 [csrc](https://github.com/Deep-Spark/vllm-iluvatar/tree/v0.31.0/csrc)、CMake、examples 和 tests。另需安装匹配的 vLLM、PyTorch、Triton、ixformer 和 CoreX 环境 |

## 3. 其它硬件是不是也这样做

**共同点在于把平台差异放进可替换接口，仓库组织方式并不统一。** 判断一个新项目时，先看上游内置平台表，再看发行包是否注册 vllm.platform_plugins，最后检查专用算子和运行时依赖。

| 平台 | 接入方式 | 与天数的关系 |
|---|---|---|
| 天数智芯 | 独立平台插件 + 通用插件 + 厂商库 + 兼容补丁 | 本文的具体实现 |
| 华为昇腾 | [vllm-ascend](https://github.com/vllm-project/vllm-ascend/blob/main/setup.py) 通过平台入口注册 Ascend | 同样采用外部硬件插件。底层设备接口、执行器和算子实现不同 |
| Google TPU | [vLLM JAX / TPU Inference](https://github.com/vllm-project/tpu-inference) 以独立硬件插件接入 | 复用 vLLM 入口，执行和编译路线可以不同，无需模仿 CUDA-like 平台 |
| NVIDIA CUDA、AMD ROCm、Intel XPU | [上游 v0.31.0 内置平台表](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/platforms/__init__.py#L214)和[当前主线平台表](https://github.com/vllm-project/vllm/blob/main/vllm/platforms/__init__.py)都包含这些平台 | 平台识别在主仓库中。仍可依赖单独的计算库，例如 [XPU 外部内核包](https://github.com/vllm-project/vllm/blob/main/docs/getting_started/installation/gpu.xpu.inc.md) |

参考 [vLLM 插件机制](https://docs.vllm.ai/en/latest/design/plugin_system/)。同一个 vLLM 接口允许内置平台和外部平台共存。安装外部 kernel 包与注册整个平台是两个层次。

## 4. Flash-Next 的代码到底分布在哪里

[Qwen3.8-Flash-Next 官方配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)使用 `Qwen4ExpForConditionalGeneration`，对应模型类型 `qwen4_exp`，文本子配置为 `qwen4_exp_text`。这是目录名与产品名不同的原因。

### 4.1 目录内的 13 个文件

| 文件 | 主要职责 |
|---|---|
| [__init__.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/__init__.py)、[config.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/config.py#L256) | 包入口，配置类及 Transformers / vLLM 配置映射 |
| [model.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L256)、[loading.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/loading.py) | 模型类、Decoder 组装、权重映射与校验、模型注册 |
| [attention.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/attention.py)、[indexer.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/indexer.py)、[qsa_cache.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/qsa_cache.py) | QSA 主注意力、压缩索引与 TopK、缓存规格及元数据 |
| [hyperconnection_base.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/hyperconnection_base.py)、[hyperconnection.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/hyperconnection.py)、[hc.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/hc.py) | 多路残差结构、门控读写流程、厂商算子包装 |
| [ple.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/ple.py)、[ple_utils.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/ple_utils.py) | n-gram 嵌入、投影、卷积窗口、嵌入表切分与加载 |
| [model_state.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model_state.py#L54) | Runner V2 的请求状态扩展，衔接 GDN 状态页、PLE 历史和 QSA 跨步分组状态 |

### 4.2 目录之外的关键依赖

| 计算或生命周期 | 跨目录调用关系 | 开发时要确认什么 |
|---|---|---|
| 模型发现 | [注册列表](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/ilu_register/__init__.py#L75) → [register_model](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L1195) → 上游 ModelRegistry | 配置解析成功、模型类已注册和可执行是三个不同检查项 |
| Gated DeltaNet | [Decoder 构造](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L292)使用上游 QwenGatedDeltaNetAttention；[插件 GDN 覆盖](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/mamba/gdn/ilu_qwen_gdn_linear_attn.py#L77)按条件注册 | [开关默认值](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/envs.py#L192)仅在 ivcore30 默认启用专用 Attention 覆盖。ivcore11 不能假定走同一路径；ChunkGatedDeltaRule 还有独立覆盖 |
| QSA | [attention.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/attention.py#L10)调用 ixformer 的 qwen_qsa_qk_norm_rope_gate、qwen_qsa_kv_store、qwen_qsa_sparse_paged_fmha；[indexer.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/indexer.py#L11)调用压缩、打分、TopK 展开；[缓存模块](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/qsa_cache.py#L41)复用插件 [ilu_indexer](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/v1/attention/backends/mla/ilu_indexer.py) 的分块函数 | 复用 MLA 目录中的工具函数不代表 QSA 等同于 MLA。核对主 KV、索引缓存、位置和分块边界 |
| MoE | [Qwen4ExpSparseMoeBlock](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L242)继承[上游 Qwen3NextSparseMoeBlock](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/qwen3_next.py#L123)，再通过 [MoE 补丁](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/ilu_patch/general_patches/patch_fused_moe_layer.py#L55)和 [IluMoERunner](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/fused_moe/runner/ilu_moe_runner.py#L72)衔接量化方法与专家后端 | 研究 Grouped GEMM 应继续追踪 method、布局和实际 backend，不能停在模型子类 |
| PLE 与量化 | [ple.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/ple.py#L28)读取 [ilu_compute](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/config/ilu_compute.py) 和 [native 配置](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/model_executor/layers/quantization/configs/native.py)，另有 [FP8 运行态配置](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/examples/iluvatar-runtime-quant/Qwen/Qwen3.8-Flash-Next/fp8-inline.yaml) | 分别记录嵌入表、Linear、专家和 KV 的精度 |
| 请求状态 | [get_model_state_cls](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L989) → Qwen4ExpModelState → 上游 MambaHybridModelState、InputBatch、RequestState、KVCacheConfig | 换批次、复用前缀、分块和结束请求时，状态必须随请求正确移动 |
| 多模态与输出 | [模型导入](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L39)复用 Qwen3.5 基类、Qwen3-VL 视觉塔和处理器，以及 vLLM 的并行嵌入、LogitsProcessor | 有视觉类不代表图文全流程已经验收。QSA [索引器](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/indexer.py#L118)要求一维位置，需检查实际配置 |

### 4.3 读一遍真实 Decoder 前向

[Qwen4ExpDecoderLayer.forward](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L356) 会携带上一子层尚未写入的输出与门控值，这让下一层可以合并残差写入和归一化。

1. 若当前层启用 PLE，先把尚未合并的残差实际写回，再加 n-gram 特征。这里会单独调用 combine。
2. 还有待合并的状态时，用 combine_and_mix 得到更新状态、当前模块输入和新的门控值；否则只进行 mix。
3. linear_attention 层用 GDN。full_attention 层根据索引器配置选择 QSA 或普通 Qwen3NextAttention，不能单凭 full_attention 这个名称判断实际内核。
4. 注意力输出送进 MLP 侧的 combine_and_mix，再执行 MoE 或普通 MLP。返回的三项是多路状态、MLP 输出、写入门控值，供后续层使用。

**对案例 7 的影响**　第三阶段只替换 [hc_combine_norm](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/hc.py#L81) 时，路径是 `Decoder.forward → GatedResidual.combine_and_mix → hc_combine_norm → hc_ops.qwen_hc_combine_norm`。最后一跳进入外部 ixformer，现有包装显式请求 ixformer_native。可在包装内选择自研实现并保留原函数做对照。只改 hc.py 并不覆盖 PLE 前单独执行的 combine。单测从 [test_hc_ops.py](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/tests/models/qwen4_exp/test_hc_ops.py#L140) 开始，再在真实层核查调用次数、残差状态和下一层输入。

### 4.4 版本边界

- **v0.31.0 标签**的 [构造检查](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L705)要求 Runner V2，拒绝 PP>1、EPLB 和投机解码等配置。虽然注册了 [Qwen4ExpMTP](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/models/qwen4_exp/model.py#L1186)，但其构造函数会抛出 NotImplementedError。该标签目录中没有独立 mtp.py。
- **后续 main 快照**的 [MTP 判断](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/vllm_iluvatar/models/qwen4_exp/model.py#L771)已不同。部署时应按镜像实际提交判断，不能从版本号、目录名或注册项推断全部能力。

## 5. 怎样确认当前容器实际加载了什么

以下命令在配套容器内执行，检查 Python 环境和源码位置。不会加载模型权重。若镜像仅包含编译产物或源码布局不同，按实际路径调整。

```bash
python3 - <<'PY'
from importlib import metadata, util
for group in ("vllm.platform_plugins", "vllm.general_plugins"):
    print(group, [(e.name, e.value) for e in metadata.entry_points(group=group)])
for name in ("vllm", "vllm_iluvatar", "ixformer", "torch", "triton"):
    spec = util.find_spec(name)
    print(name, spec.origin if spec else "missing")
PY
```

再在一次测试请求的实际 GPU worker 中检查 Decoder、linear_attn、self_attn、mlp 和专家 runner 的类路径，记录量化方法和设备轨迹。入口可发现仅证明包已安装。需要判断某个算子是否被替换时，在候选函数记录一次命中，再核对对应的设备 kernel。
