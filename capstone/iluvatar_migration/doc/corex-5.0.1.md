# CoreX 5.0.1 与 vllm-iluvatar 0.31.0 启动和验证

脚本默认使用 `dev-community-acr-registry.cn-shanghai.cr.aliyuncs.com/dev-community/vllm-iluvatar:0.31.0_py3.12-corex.5.0.1-ubuntu24.04-x86_64`。已在宿主机加载该镜像时，完成宿主机预检后可直接进入第 2 节。检查已有环境变量和配置文件中的镜像覆盖项。默认以 `privileged` 模式开放宿主机全部设备，包括所有显卡。仅在可信环境使用。需要限制显卡时显式指定 `exact`。

第 1 节的镜像摘要、入口和架构说明仅适用于默认镜像。旧配置文件若指定了 Toolkit，请更新或删除其中的镜像设置，也可按第 2 节用 `--image` 覆盖。

[返回案例 7](../README.md) · [启动脚本](../script/run_corex_container.sh) · [推理软件栈](software-stack.md)

以下命令在天数 GPU **Linux 宿主机的 Bash** 中执行，标明“容器内”的除外。宿主机已安装 Docker，且能访问本地 Docker 守护进程。示例使用 sudo，已有权限时可省略。脚本常驻容器并进入 Shell，模型服务需要另行启动。

## 1. 下载地址与版本

| 内容 | 下载或核对入口 |
|---|---|
| 官方 vllm-iluvatar 镜像 | [天数开发者社区 · 大模型推理](https://developer.iluvatar.com/mirrors?category=%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%8E%A8%E7%90%86&image=vllm-iluvatar) |
| 宿主机驱动 | [天数开发者社区 · ix-driver](https://developer.iluvatar.com/mirrors?category=%E5%85%A8%E9%83%A8&image=ix-driver)，选择匹配卡型、内核及 x86_64 的 5.0.1 发布包 |
| 版本与挂载要求 | [0.31.0 说明](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/release/0.31.0/index.md) · [官方安装步骤](https://github.com/Deep-Spark/vllm-iluvatar/blob/329e8612db11a42b83aab40e70855b7a7ec049db/docs/getting_started/installation.md) |

2026-12-14 通过官方 Registry 核对了下列标签、OCI 清单与配置。镜像为 Ubuntu 24.04、Python 3.12、x86_64，**编译目标为 ivcore11**，镜像层压缩大小合计约 7.55 GB，解压和缓存还需额外空间。默认入口为 `vllm serve`，脚本将其覆盖为 `/bin/sleep infinity`。若 CPU 为 ARM 或 GPU 不是 ivcore11，请先取得适配镜像。不能仅凭 32 GiB 显存判定架构。

### 宿主机预检

```bash
uname -m
uname -r
sudo docker version
sudo docker info --format '{{.DockerRootDir}}' | xargs -r df -h
/usr/local/corex/bin/ixsmi
ls -l /dev/itrctl /dev/iluvatar*
ls -l /usr/local/corex/lib64/{libcuda.so,libcuda.so.1,libixml.so}
sudo docker ps --format 'table {{.Names}}\t{{.Ports}}'
sudo ss -ltn 'sport >= :7501 and sport <= :7599'
```

如果宿主机仍是 4.4.0 或 4.5.0，先保留旧服务、驱动包和恢复方案，在维护窗口按对应卡型的官方驱动包说明进行升级并重新运行预检。脚本不会替换驱动。两套镜像可以保留，但共用宿主机内核驱动，不能据此认定旧服务升级后一定兼容。不要让测试请求占用正在运行旧业务的卡。

### 默认镜像的在线拉取与摘要核验

```bash
export COREX_IMAGE='dev-community-acr-registry.cn-shanghai.cr.aliyuncs.com/dev-community/vllm-iluvatar:0.31.0_py3.12-corex.5.0.1-ubuntu24.04-x86_64'
export EXPECTED_DIGEST='sha256:9b4106e1f9acb666149cf5213b7c217f23f66373ba933789347971faf39c19cb'
sudo docker pull "$COREX_IMAGE"
sudo docker image inspect "$COREX_IMAGE" --format '{{json .RepoDigests}}'
sudo docker image inspect "$COREX_IMAGE" --format '{{.Architecture}} {{json .Config.Entrypoint}}'
sudo docker image inspect "$COREX_IMAGE" --format '{{range .Config.Env}}{{println .}}{{end}}' | grep '^COREX_ARCH='
sudo docker image inspect "$COREX_IMAGE" --format '{{range .RepoDigests}}{{println .}}{{end}}' | grep -F "@$EXPECTED_DIGEST"
```

最后一条应输出含该摘要的仓库地址。若标签更新，先确认发布变更。需要严格复现时可改用摘要拉取，首次启动与后续复用须保持相同镜像引用。

```bash
export COREX_IMAGE="${COREX_IMAGE%:*}@$EXPECTED_DIGEST"
sudo docker pull "$COREX_IMAGE"
```

### 离线服务器可选操作

使用标签方式在联网机器核验后导出。把两个文件传到目标机同一目录。目标端加载相同标签后可直接按默认配置启动。归档校验与 Registry 摘要是两种不同校验。

```bash
# 联网端，使用上面在线拉取的标签
sudo docker save -o corex501-vllm031.tar "$COREX_IMAGE"
sudo sha256sum corex501-vllm031.tar > corex501-vllm031.tar.sha256

# 目标端
sudo sha256sum -c corex501-vllm031.tar.sha256 && sudo docker load -i corex501-vllm031.tar
```

## 2. 选择镜像、传入挂载目录并启动

在 AI_system 仓库根目录设置脚本路径，然后从下面三种方式中选择一种。**挂载目录通过环境变量传入，写在 `bash` 前面**。镜像参数写在脚本名之后、启动模式之前。

```bash
export RUN501="$PWD/capstone/iluvatar_migration/script/run_corex_container.sh"
bash -n "$RUN501"
```

### 方式一：使用默认目录

默认将宿主机的 `/data01/vic/workspace/tianshu/AI_system` 读写挂载到容器内的 `/workspace/AI_system`。

```bash
bash "$RUN501" --dry-run
bash "$RUN501"
```

### 方式二：只传宿主机目录

将 `/data02/vic/AI_system` 换成宿主机上已存在的项目目录。以下设置仅对这一次启动生效，容器内仍使用 `/workspace/AI_system`。

```bash
HOST_PROJECT_DIR="/data02/vic/AI_system" bash "$RUN501"
```

### 方式三：同时指定宿主机目录和容器内目录

用 `export` 让当前终端的预览、启动和后续检查使用相同配置。容器内目录也是进入容器后的工作目录，须使用绝对路径。下例中模型位于容器内的 `/workspace/custom/models`。后续示例中的 `/workspace/AI_system` 也要相应替换。

```bash
export HOST_PROJECT_DIR="/data02/vic/AI_system"
export CONTAINER_PROJECT_DIR="/workspace/custom"
bash "$RUN501" --dry-run
bash "$RUN501"
```

如果脚本同目录的 `.env` 或 `ENV_FILE` 指定的文件中给同名变量赋值，可能覆盖命令行传入的路径。请在预览中核对 `-v` 和 `-w`。已有同名容器更换挂载目录时，按第 4 节保留旧容器并重新创建。

### 可选：传入其他镜像

省略 `--image` 时，脚本依次读取当前模式的 `PRIVILEGED_IMAGE` 或 `EXACT_IMAGE`、`COREX_IMAGE`，最后使用默认的 vllm-iluvatar 0.31.0。显式传入的 `--image` 优先级最高，支持标签或摘要。下面以 Toolkit 为例，按需替换镜像地址和宿主机目录。

```bash
IMAGE='dev-community-acr-registry.cn-shanghai.cr.aliyuncs.com/dev-community/corex-toolkit:5.0.1_py3.12-corex.5.0.1-ubuntu24.04-x86_64'
export HOST_PROJECT_DIR="/data01/vic/workspace/tianshu/AI_system"
bash "$RUN501" --dry-run --image "$IMAGE"
bash "$RUN501" --image "$IMAGE"
# 退出容器后，在宿主机用同一镜像执行检查
bash "$RUN501" --image "$IMAGE" privileged /usr/local/corex/bin/ixsmi
```

`--image` 只对本次调用生效。后续复用该容器时也要带上相同参数，或将镜像引用保存到 `COREX_IMAGE`。Toolkit 需另行准备 vLLM 才能执行第 3 节的推理验证。切换已有同名容器的镜像请参阅第 4 节。

### 核对实际挂载

启动后会进入 `corex501_qwen` 的 Bash。**运行 `exit` 后容器继续运行**。在宿主机执行以下命令，最后一条会列出宿主机路径、容器内路径和读写状态。使用方式二时，前两条脚本命令也要加上相同的 `HOST_PROJECT_DIR` 前缀。

```bash
bash "$RUN501" privileged /usr/local/corex/bin/ixsmi
bash "$RUN501" privileged bash -lc 'pwd; ls -ld models capstone/iluvatar_migration'
sudo docker port corex501_qwen 7501/tcp
sudo docker port corex501_qwen 7599/tcp
sudo docker inspect corex501_qwen --format '{{range .Mounts}}{{println .Source "->" .Destination "rw=" .RW}}{{end}}'
```

### 配置选择

| 配置 | 默认值及行为 |
|---|---|
| 项目挂载 | `HOST_PROJECT_DIR` → `CONTAINER_PROJECT_DIR`，可读写。工作目录相同，模型目录默认为宿主机项目下的 `models`。旧容器和新容器会共享实际文件，避免并发写同一日志、PID 文件或权重 |
| 精确设备 exact | `GPU_DEVICE_IDS=0,1` 和 `/dev/itrctl`，仅映射选定设备。`/usr/src`、`/lib/modules` 同路径只读 |
| 特权 privileged（默认） | 沿用原脚本的全设备权限与 `/dev`、`/usr/src`、`/lib/modules` 读写挂载，不受 GPU_DEVICE_IDS 隔离。只在可信测试环境确有需要时使用 |
| 驱动映射 | 两种模式均按官方宿主机驱动方案增加四个同路径只读文件，即上文的 libcuda.so、libcuda.so.1、libixml.so、ixsmi。保留镜像自身 SDK |
| 端口 | Docker 发布 `7501-7599:7501-7599`，默认所有宿主机地址。7501–7506 依次为文本生成、Embedding、Reranker、视觉生成、视觉 Embedding、视觉 Reranker。映射本身不会启动这些服务 |
| 常驻方式 | `--restart unless-stopped`、`--shm-size=32g`、`--pid=host`。模型进程不随常驻容器自动恢复。按业务网络限制端口对外访问 |
| 镜像与配置 | COREX_IMAGE 可覆盖默认镜像，兼容 EXACT_IMAGE、PRIVILEGED_IMAGE。脚本只加载同目录的 .env 或显式 ENV_FILE，按 Bash 脚本执行，仅使用可信配置 |

单卡与特权是**首次创建时的替代选项**，不要和已占用相同端口的容器同时启动。先预览，再按需选择其中一条实际启动命令。

```bash
GPU_DEVICE_IDS=1 bash "$RUN501" --dry-run exact
GPU_DEVICE_IDS=1 bash "$RUN501" exact
# 或选择特权方式
bash "$RUN501" --dry-run privileged
bash "$RUN501" privileged
```

### 跨终端保存挂载目录

先用 `export` 设置需要保存的路径。未设置的路径会采用默认值。下列命令同时保存卡号和镜像引用，不写入 API 密钥。已有配置文件请直接编辑，命令不会覆盖它。

```bash
export ENV_FILE="$HOME/.corex501-container.env"
if [[ ! -e "$ENV_FILE" ]]; then
  (umask 077; printf 'HOST_PROJECT_DIR=%q\nCONTAINER_PROJECT_DIR=%q\nGPU_DEVICE_IDS=%q\nCOREX_IMAGE=%q\n' \
    "${HOST_PROJECT_DIR:-/data01/vic/workspace/tianshu/AI_system}" "${CONTAINER_PROJECT_DIR:-/workspace/AI_system}" \
    "${GPU_DEVICE_IDS:-0,1}" "${COREX_IMAGE:-dev-community-acr-registry.cn-shanghai.cr.aliyuncs.com/dev-community/vllm-iluvatar:0.31.0_py3.12-corex.5.0.1-ubuntu24.04-x86_64}" > "$ENV_FILE")
fi
# 新终端从 AI_system 根目录执行
export RUN501="$PWD/capstone/iluvatar_migration/script/run_corex_container.sh"
export ENV_FILE="$HOME/.corex501-container.env"
bash "$RUN501"
```

仅在 `exact` 模式下使用 `GPU_DEVICE_IDS`。例如只使用 1 号卡时，保存前执行 `export GPU_DEVICE_IDS=1`，启动时执行 `bash "$RUN501" exact`。脚本发现已有同名容器的配置签名或镜像 ID 不一致时会拒绝复用，不会自动删除旧容器。

## 3. 容器内验证

在新容器 Bash 执行。预期看到匹配的 0.31.x、天数平台、适配的编译目标和 GPU 计算结果。与宿主机 ixsmi 对照实际卡号，单卡映射后容器内逻辑编号可能变化。

```bash
cd /workspace/AI_system
/usr/local/corex/bin/ixsmi
python3 -m pip show vllm vllm-iluvatar torch triton ixformer
python3 - <<'PY'
import torch
import vllm_iluvatar._C
from vllm.platforms import current_platform

print(type(current_platform), torch.ops._C.compiled_cuda_arch())
assert torch.cuda.is_available() and torch.cuda.device_count() > 0
for i in range(torch.cuda.device_count()):
    x = torch.ones((32, 32), device=f"cuda:{i}", dtype=torch.float16)
    torch.testing.assert_close(x @ x, torch.full_like(x, 32))
    print(i, torch.cuda.get_device_name(i), "FP16 matmul OK")
PY
```

### 可选：启动 Qwen3-8B 验证 7501

先确认 GPU 空闲且存在对应模型。此处独立执行 vLLM，绕开 AIagent 旧版服务脚本可能重新加载的 9501 端口和旧参数。密钥在两个终端输入相同值。密钥输入不会出现在 shell 历史中。服务对所有容器网卡监听，请在受控内网运行。

```bash
# 容器内，前台运行，按 Ctrl+C 停止
read -rs -p 'API Key: ' VLLM_API_KEY; echo
export VLLM_API_KEY
test -s /workspace/AI_system/models/Qwen3-8B/config.json && test -n "$VLLM_API_KEY" && \
CUDA_VISIBLE_DEVICES=0 vllm serve /workspace/AI_system/models/Qwen3-8B \
  --served-model-name qwen3-8b --host 0.0.0.0 --port 7501 \
  --dtype float16 --tensor-parallel-size 1 --max-model-len 4096 \
  --max-num-seqs 1 --gpu-memory-utilization 0.85 --enforce-eager
```

上述命令假定容器内逻辑卡 0 空闲。模型缺失时先准备权重，容器脚本不会下载模型。等待服务就绪，在宿主机另一个终端执行。

```bash
read -rs -p 'API Key: ' VLLM_API_KEY; echo
curl -fsS http://127.0.0.1:7501/health && echo 'health OK'
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:7501/v1/models
curl -fsS http://127.0.0.1:7501/v1/chat/completions \
  -H "Authorization: Bearer $VLLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"请回答 2+3 等于多少"}],"max_tokens":64,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
unset VLLM_API_KEY
```

检查返回的模型名和非空回答，不能仅凭健康检查认定推理成功。前台服务日志在启动终端，`docker logs` 主要记录常驻进程。

## 4. 日常管理及保留旧容器

```bash
# 宿主机，默认容器名
sudo docker ps -a --filter name=corex501_qwen
sudo docker exec -it -w /workspace/AI_system corex501_qwen bash
sudo docker stop corex501_qwen
sudo docker start corex501_qwen
# 或直接用同一份配置启动并进入
bash "$RUN501"
```

需要更换设备、模式、镜像或挂载时，先确认可中断新容器中的任务，再停止、改名保留现场，修改配置后重新创建。不要同时启动占用 7501–7599 的两份容器。

```bash
sudo docker stop corex501_qwen &&
sudo docker rename corex501_qwen "corex501_qwen_backup_$(date +%Y%m%d_%H%M%S)"
# 检查并更新配置后
bash "$RUN501" --dry-run
bash "$RUN501"
```

遇到端口冲突检查整个 99 端口范围。遇到扩展导入失败或计算异常，先核对驱动、四个文件挂载、GPU 架构和镜像摘要，再定位模型参数。旧服务仍用其自己的端口和配置。
