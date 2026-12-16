# 阶段 1 · Qwen3-8B Fused Add RMSNorm

[案例总览](../../README.md) · [验收计划](../../doc/operator-migration-plan.md) · [CoreX 容器](../../doc/corex-5.0.1.md)

第一步验证独立算子。**天数是目标平台，本机 NVIDIA 是回归平台**。构建、测试都从 `capstone/iluvatar_migration` 运行，无需编译仓库里的其他 CUDA 实验。

本实验使用 IR 提供者补丁和 C ABI。要学习如何在保留 GPTQ Method 的前提下注册 LinearKernel 与 `torch.ops`，可独立运行 [W4A16 GEMM](../w4a16_gemm/README.md)，无需应用本实验的补丁。

## 天数 GPU 上编译和运行

进入已挂载项目、含 CoreX 开发工具和匹配 PyTorch 的 Linux 容器。先用 `ixsmi` 核对设备，再按实际卡型选择架构，默认 `ivcore11`。需要 CMake ≥ 3.22、CoreX Clang、头文件和运行时库。算子测试无需模型权重或启动 vLLM。

```bash
cd /workspace/AI_system/capstone/iluvatar_migration
bash script/check_add_rms.sh
# 配套 vLLM 镜像中再与厂商实现做同输入对照
bash script/check_add_rms.sh --ixformer
```

脚本使用 `COREX_HOME`、`COREX_SDK_DIR` 或默认的 `/usr/local/corex`，可传 `PYTHON=/path/to/python3` 和 `COREX_ARCH=ivcore30`。输出包含编译命令、GPU、PyTorch、每组误差与最终 PASS。缺少 SDK、GPU 或显式要求的 ixformer 时会失败。仅编译时可执行以下命令，按需覆盖 `-DCOREX_HOME`。

```bash
cmake -S . -B build/corex-ivcore11 -DILU_BACKEND=corex -DCOREX_ARCH=ivcore11 -DBUILD_TESTING=OFF
cmake --build build/corex-ivcore11 --verbose
```

## NVIDIA 本机回归

Windows 示例使用 VS 2022、CUDA 13、RTX 5060。先激活装有 GPU 版 PyTorch 的 Python 环境。更换 GPU 时将 120 改为对应架构号。

```powershell
cmake -S . -B build/cuda -G "Visual Studio 17 2022" -A x64 -DILU_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=120 "-DPython3_EXECUTABLE=$((Get-Command python).Source)"
cmake --build build/cuda --config Release
ctest --test-dir build/cuda -C Release -V
```

## 选型和实现

| 层次 | 首版选择 | 理由 |
|---|---|---|
| 计算 | [CUDA C++ 内核](csrc/add_rms.cu) | 一个 block 处理一行，256 个线程各保留 16 个 FP32 和。共享内存树归约，不依赖固定 warp 宽度、PTX 或专用指令 |
| 编译与运行 | [CoreX Clang / NVCC](CMakeLists.txt) | 天数用 `-x ivcore` 和 SDK 的 cudart，NVIDIA 用 NVCC。两边共享源码，分别生成各自的二进制 |
| 接口 | [Python 适配层](ilu_add_rms.py) + C ABI | PyTorch 负责显存、设备和当前流。只把指针、行数、流传入动态库，避免依赖 libtorch 的 C++ ABI。首版限 eager 推理 |
| 正确性 | [PyTorch 分步参考](check.py) + 可选 ixformer | 同一输入各自复制，分别核对两个结果。Triton 可作为之后的独立性能对照，当前固定形状无需维护两份 GPU 内核 |

编译路径参考 [vllm-iluvatar v0.31.0 的 CMake](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/CMakeLists.txt)、[编译器查找逻辑](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/cmake/FindCOREXCOMPILER.cmake)和 [CoreX 独立编译示例](https://github.com/LeelaChessZero/lc0/blob/master/meson.build)。不要求系统 CMake 原生识别 ivcore。

### 数值和写回约定

输入为同一设备、连续且互不重叠的 FP16 张量，`x` 和 `x_residual` 形状为 `[T, 4096]`，`weight` 为 `[4096]`。每行按下式计算，保留未舍入的 z 用于归一化。

```text
z          = fp32(x) + fp32(x_residual)
x_residual = fp16(z)
x          = fp16(z * rsqrt(mean(z²) + 1e-6) * fp32(weight))
return x, x_residual
```

返回对象与输入对象相同。权重只读。测试检查残差完全一致，归一化按 `atol=rtol=0.002` 检查，额外报告最大相对误差（分母下限 1e-6）、RMSE、NaN 和 Inf。厂商对照以[插件测试](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/tests/kernels/core/test_ir_provider.py)的 0.01 为初始绝对和相对容差，并打印厂商输出别名。接入前还需确认 ixformer 的实际舍入和别名约定。

### 可选的 vLLM 试接与回退

[补丁](provider.patch)针对 [v0.31.0 的 iluvatar 提供者](https://github.com/Deep-Spark/vllm-iluvatar/blob/v0.31.0/vllm_iluvatar/kernels/ilu_ops.py)，只改已有的带残差入口，影响该入口的所有匹配调用。先完成同卡对照。以下命令仅用于与镜像版本匹配、可导入且已构建原生扩展的插件开发副本，`PLUGIN_DIR` 指向其仓库根目录。

```bash
export PYTHONPATH="$PWD/experiments/01_add_rms:$PLUGIN_DIR${PYTHONPATH:+:$PYTHONPATH}"
export AI_SYSTEM_ILU_LIBRARY="$PWD/build/corex-${COREX_ARCH:-ivcore11}/experiments/01_add_rms/libilu_add_rms.so"
PATCH="$PWD/experiments/01_add_rms/provider.patch"
git -C "$PLUGIN_DIR" apply --check "$PATCH" && git -C "$PLUGIN_DIR" apply "$PATCH"
python3 -c 'import vllm_iluvatar.kernels.ilu_ops as p; print(p.__file__)'
export AI_SYSTEM_ILU_OP=add_rms
python3 -m pytest "$PLUGIN_DIR/tests/kernels/core/test_ir_provider.py" -q
```

确认导入路径指向开发副本，再按[部署指南](../../doc/corex-5.0.1.md)用 `--enforce-eager` 启动全新 worker。未启用、形状或布局不符、非 FP16、缺少权重、覆盖 variance_size、编译或捕图时，适配层让原提供者继续处理。显式启用后若动态库缺失或启动失败，直接报错，防止残差被重复累加。

回退时设置 `export AI_SYSTEM_ILU_OP=off` 并重启 worker。要撤销开发副本的补丁可执行 `git -C "$PLUGIN_DIR" apply -R "$PATCH"`。独立测试脚本仅在自己的进程内切换开关。

## 验证记录

2026-12-15 在 RTX 5060（sm_120，驱动 580.88）、NVCC 13.0.88、PyTorch 2.8.0+cu129 上通过 Release 测试。随机种子 42，非默认流。T 取 1、2、7、16、128、512、2048，另测零、微小值和大幅值。残差最大绝对误差 0，归一化最大绝对误差 0.00390625，最大相对误差约 0.000976，无 NaN/Inf。开关关闭及 13 组不支持输入均回退。Compute Sanitizer memcheck 报告 0 个错误。

同步检查单独进行。Windows 上通过 PyTorch 运行 synccheck 时，脚本打印 PASS 后工具未正常退出。改用 CUDA Runtime 直接分配全零输入并调用同一 DLL，以上 7 种行数的 synccheck 报告 0 个错误。

补丁通过官方 v0.31.0 文件的应用检查，模拟厂商函数验证了分支切换。**待验证**的项目包括 CoreX 编译和上卡运行、ixformer 同卡对照、实际 vLLM 提供者命中、整模 Prefill/Decode、图模式与性能。默认关闭候选。
