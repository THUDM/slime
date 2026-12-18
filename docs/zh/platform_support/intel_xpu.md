# Intel XPU

本文介绍如何在 Intel GPU 上运行 slime 的 SGLang rollout 引擎。

已测试硬件：Intel Arc Pro B70。PyTorch XPU 与 SGLang XPU 后端支持的其他 GPU（Arc、Data Center GPU Max）使用同一镜像。

已测试的配置中，Intel GPU **只负责 rollout**。训练运行在另一台 CUDA 主机上，并将更新后的权重发送给 XPU 引擎。本文不涉及在 XPU 上进行 Megatron 训练。

## 加速器选择

当 `torch.xpu` 可用且没有 CUDA 设备时，slime 会选择 `xpu` 加速器（`slime.utils.accelerator`）。CUDA 的优先级更高，因此同时具有两类设备的主机仍使用 CUDA。进程组使用 `xccl`（oneCCL）后端。

设备可见性由 `ONEAPI_DEVICE_SELECTOR`（`level_zero:` 项，Ray 会导出该变量）或 `ZE_AFFINITY_MASK` 决定。

以下仅限 CUDA 的功能在 XPU 上关闭：int4 扩展、NVML CPU 亲和性、SGLang fp8 工具以及严格 fp32 logits。bf16 支持由 `torch.xpu.is_bf16_supported()` 判断。

## 环境准备

构建镜像（需在 slime 仓库根目录下执行）：

```bash
docker build -f docker/Dockerfile.xpu . -t slimerl/slime:xpu
```

该镜像使用与 `docker/Dockerfile` 相同的 SGLang commit 和 `docker/patch/${PATCH_VERSION}` 补丁，基于 PyTorch XPU 与 Intel compute runtime。镜像包含为 XPU 构建的 `torch_memory_saver`（用于 `release_memory_occupation` / `resume_memory_occupation`）以及 NIXL Python 包。传入 `--build-arg INSTALL_NIXL=0` 可不安装 NIXL。

启动容器：

```bash
docker run --rm -it \
  --device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128) \
  --ipc=host --network host \
  slimerl/slime:xpu /bin/bash
```

如需将容器固定到某一张卡，可只传入该卡对应的 `/dev/dri/card*` 与 `/dev/dri/renderD*` 设备（而非整个 `/dev/dri`），或设置 `ZE_AFFINITY_MASK=<index>`。

## 启动 rollout 引擎

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --device xpu --tp 1 \
  --host 0.0.0.0 --port 30000
```

必须指定 `--device xpu`。

## 从训练端连接

在 CUDA 主机上运行训练，并将 XPU 引擎作为外部 rollout 引擎接入：

```bash
python train.py \
  --rollout-external-engine-addrs <xpu-host>:30000 \
  --update-weight-transport disk \
  --update-weight-disk-dir /shared/fs/full-updates \
  ...
```

NCCL 无法连接 CUDA 与 XPU 设备，因此请使用不依赖共享集合通信组的传输方式，例如 `disk`：训练端将 HF checkpoint 写入两台主机都能访问的目录，各引擎通过 `update_weights_from_disk` 重新加载。具体选项见[外部 Rollout 引擎](../advanced/external-rollout-engines.md)。
