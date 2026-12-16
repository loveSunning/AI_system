# 独立实验 · 用原 GPTQ Method 接入自研 W4A16 GEMM

[案例总览](../../README.md) · [三种注册方式笔记](../../doc/linear-gemm-registration.md) · [Add RMSNorm 对照](../01_add_rms/README.md)

目标是让 vLLM 0.31.0 的 GPTQ Linear 能选到自己的 GEMM。实验组合 **① 注册 LinearKernel + ③ 注册 PyTorch Operator**。保留原来的配置、Method 和选择器。可先用合成张量验证，无需下载 checkpoint。该实验独立于四阶段迁移计划，默认不构建、不注册。

| 读代码的顺序 | 职责 |
|---|---|
| [pyproject.toml](pyproject.toml) → [registration.py](ilu_w4a16_plugin/registration.py) | 通用插件入口，开关打开后在当前进程加载动态库，向当前平台的 MP 列表追加一次 |
| [kernel.py](ilu_w4a16_plugin/kernel.py) | 实现 `MyW4A16LinearKernel`，检查本地分片，加载后整理连续布局，前向恢复输入前导维度并加 bias |
| [binding.cpp](csrc/binding.cpp) | 注册 `ilu_learning::w4a16_gemm` 和 CUDA 实现，检查张量、切设备、分配输出并使用 PyTorch 当前流 |
| [w4a16_gemm.cu](csrc/w4a16_gemm.cu) | 融合解包、反量化与乘加。NVIDIA 的 M ≤ 4 用点积，M > 4 用四个 warp 合算 16×64 输出块。CoreX 编译只保留点积 |
| [tests/](tests/) | 独立数值测试、单算子基准和可选 vLLM 建层测试 |

## 1. 编译与单算子回归

从 `capstone/iluvatar_migration` 运行。使用 CMake ≥ 3.22 及与目标设备匹配、带 C++ 头文件和库的 PyTorch。这个扩展直接链接当前 Python 环境的 libtorch，切换环境或后端后用新的构建目录。无需安装 Python 插件就可以跑 CTest。

### NVIDIA · Windows PowerShell

激活 GPU 版 PyTorch 环境，下面的 120 对应本机 RTX 5060。按实际卡型设置架构，WMMA 路径要求工具链支持相应的 SM 70 或以上目标。

```powershell
cmake -S . -B build/gemm-cuda -G "Visual Studio 17 2022" -A x64 -DILU_BACKEND=cuda -DILU_BUILD_W4A16=ON -DCMAKE_CUDA_ARCHITECTURES=120 "-DPython3_EXECUTABLE=$((Get-Command python).Source)"
cmake --build build/gemm-cuda --config Release
ctest --test-dir build/gemm-cuda -C Release -V
$lib = (Resolve-Path build/gemm-cuda/experiments/w4a16_gemm/Release/ilu_w4a16.dll).Path
Push-Location experiments/w4a16_gemm
python -m tests.benchmark_gemm --library $lib
Pop-Location
```

### 天数 · [CoreX 开发容器](../../doc/corex-5.0.1.md)

先用 `ixsmi` 和 `python3 -c 'from ixformer import cuda; print(cuda.cuda_arch)'` 核实设备。以下按 ivcore11 举例。容器需提供兼容的 CUDA dispatch key、c10_cuda、torch_cuda、C++ 编译器和 CoreX SDK。这里的 CMake 配置与设备执行仍待实机验证。

```bash
cd /workspace/AI_system/capstone/iluvatar_migration
build=build/gemm-corex-${COREX_ARCH:-ivcore11}
cmake -S . -B "$build" -DILU_BACKEND=corex -DILU_BUILD_W4A16=ON \
  -DCOREX_HOME="${COREX_HOME:-${COREX_SDK_DIR:-/usr/local/corex}}" \
  -DCOREX_ARCH="${COREX_ARCH:-ivcore11}" -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$build" --target ilu_w4a16 --verbose
ctest --test-dir "$build" -R '^w4a16_corex$' -V
export AI_SYSTEM_W4A16_LIBRARY="$PWD/$build/experiments/w4a16_gemm/libilu_w4a16.so"
(cd experiments/w4a16_gemm && python3 -m tests.benchmark_gemm --library "$AI_SYSTEM_W4A16_LIBRARY")
```

Linux NVIDIA 可用同一套命令，将 `build` 改为 `build/gemm-cuda`，配置为 `-DILU_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=<实际架构号>`，去掉两个 CoreX 参数，CTest 过滤项改为 `^w4a16_cuda$`。

## 2. 核对权重契约

只接受 **对称 GPTQ 4 bit、uint4b8、FP16 激活和输出、连续分组、无激活重排**。K 和 N 都按 TP 本地分片计算。先用 `desc_act=false`、单卡、eager 模式。该案例没有实现任意 `g_idx`、非对称零点、BF16、MoE、Marlin 已重排权重或 AWQ 布局。

| 参数 | 形状与含义 |
|---|---|
| `x` | FP16 `[..., K]`，封装展平为 `[M, K]`，M 为本次送入的 token 数 |
| `qweight` | int32 `[K/8, N]`。每个字存同一列连续 8 个权重，低四位对应最小 K 索引 |
| `scales` | FP16 `[K/G, N]`。G ∈ {32, 64, 128}，K 必须包含整数个组 |
| `qzeros` | 原 GPTQ Method 仍创建这个参数。仅当配置为 `zero_points=False` 且类型为 `uint4b8` 时，按固定偏置 8 解码，无需读它 |
| 输出 | FP16 `[..., N]`，可选 bias 在 GEMM 返回后加一次。封装要求 N 为 8 的倍数，底层算子还单测非对齐 N |

```text
code[k,n] = (uint32(qweight[k//8,n]) >> (4 * (k % 8))) & 15
W[k,n]    = fp16((code[k,n] - 8) * scales[k//G,n])
Y[m,n]    = fp16(sum_k(fp32(X[m,k]) * fp32(W[k,n])))
```

设备只解包当前计算用的权重，累加用 FP32。测试从[打包前的整数值](tests/inputs.py)独立构建 W，禁用 TF32 后用 FP32 矩阵乘作为参考。布局已经符合计算需求，所以没有额外的 repack 内核。若改用其他布局，先在加载阶段转换一次，再更新支持性检查和对照测试。

## 3. 验证真正的 GPTQ 建层路径

以下在已安装配套 vLLM 0.31.0 的 Linux 环境运行。沿用上文的动态库绝对路径。安装的是 Python 入口，`pip` 不会自动构建 C++ 库。

```bash
cd experiments/w4a16_gemm
python3 -m pip install --no-build-isolation --no-deps -e .
export AI_SYSTEM_ILU_OP=w4a16
unset VLLM_ILU_LINEAR_BACKEND
python3 -m tests.smoke_vllm --iluvatar
# 纯上游 NVIDIA 环境将上一行换成 python3 -m tests.smoke_vllm
```

[建层测试](tests/smoke_vllm.py)通过 `load_general_plugins()` 验证入口发现和重复注册，再在该测试进程内暂时只留下自研 MP 候选。真实 Method 仍会执行平台检查、选择器和参数创建。随后填入合成权重，验证加载后处理、无 bias 的单 token、带 bias 的非连续三维输入和不兼容配置拒绝。依次检查 `registered`、`selected`、`PASS`。这一步验证指定路径可用，不能证明默认优先级下会命中。

整模验证时保留安装和环境变量，从全新 worker 启动。仅选择符合上述契约、实际使用 AutoGPTQ 的权重。原始 FP16 Qwen3-8B 不会进入该路径。

```bash
vllm serve "$GPTQ_MODEL" --dtype half --enforce-eager --tensor-parallel-size 1
```

- 核对 worker 导入的插件、`VLLM_PLUGINS` 允许列表与 `AI_SYSTEM_W4A16_LIBRARY`。启用后库路径错误会直接报错。
- 正常注册保持追加顺序。前面的候选可能先胜出。若需在专用测试进程排查，可根据 `registered` 输出用 `VLLM_DISABLED_KERNELS` 逐个排除前面的类名，逗号分隔。这会影响其他层，有些层可能因此无可用实现。天数显式 `gptq_marlin` 分支不会查询上游列表。
- 查看 Method 日志是否选中 `MyW4A16LinearKernel`，在设备轨迹确认 `packed_dot` 或 `packed_mma`，再比较首步 logits 和连续解码结果。只要 `can_implement` 拒绝，选择器就继续看其他可用类。已经选中后遇到布局不匹配会报错，不能静默复用另一套已重排的权重。
- 回退时停止服务，在启动环境执行 `export AI_SYSTEM_ILU_OP=off`，恢复测试前的后端和禁用列表设置，重启 worker。修改开关不会移除已有进程里的类和算子。尚未注册 Fake/Meta，图编译和捕图需另测。

## 4. 本机记录与优化方向

2026-12-16，Windows、RTX 5060、CUDA 13、PyTorch 2.8.0+cu129，Release。两项 CTest 通过。[正确性测试](tests/test_correctness.py)在非默认流覆盖 8 组形状，含 M=0、1、4、5、16、17、65、128，另测已知位模式和 7 个异常参数组合。按 `atol=rtol=0.002` 联合容差通过，最大绝对误差 0.015625。Compute Sanitizer 以 `--tool memcheck --target-processes application-only` 运行报告 0 个错误。反汇编可见 `HMMA.16816.F32`。

[基准程序](tests/benchmark_gemm.py)固定 K=N=4096、G=128。每项预热 20 次，用 CUDA Event 计时 100 次，取 3 轮均值的中位数。单位为微秒/次。对照组预先展开 FP16 权重，计时不含权重准备。两列都包含输出分配，不含 bias。

| M | 自研 W4A16 | 稠密 FP16 `x @ w` |
|---:|---:|---:|
| 1 | 95.19 | 130.04 |
| 4 | 135.26 | 91.93 |
| 16 | 189.73 | 95.22 |
| 128 | 559.75 | 114.78 |

这次只有 M=1 更快。可优先研究小 M 的 K 维并行、大 M 的共享内存复用和流水线，再对照同卡 Marlin 或厂商 W4A16。以上数字不能推断天数性能或整模加速。原 Method 和选择器的源码片段已在模拟依赖下走通，**完整 vLLM、天数插件、CoreX 上卡和真实 checkpoint 仍待验证**。
