# 真武 PPU（SAIL）

本教程介绍如何在真武 PPU（M890P / 810E）上用 SAIL SDK 运行 Slime。

基于 SAIL 软件栈，PPU 可复用 Slime 现有的 accelerator 后端，无需新增 accelerator 类即可运行 Slime。镜像沿用官方 Dockerfile 的依赖要求，替换为 flytiger 上的 SAIL 构建的软件栈。对于 SGLang patch，我们采用 patch-in-patch 的形式，只修改 Slime 的 SGLang patch 和 PPU SGLang 有行号漂移和冲突的部分。Slime 源码侧只有两项 PPU 专属修复。适配过程与 patch 栈详见 [docker/ppu_patch/v0.5.21/README](https://github.com/THUDM/slime/blob/main/docker/ppu_patch/v0.5.21/README.md)。

## 已验证功能

在真武 M890P 上实测（Slime main @ `7acc8813`）；单卡 E2E、精度门禁、`test_accelerator` 与 CI 单测在 810E 上用同一镜像复测：

| 功能 | 验证方式 | 结果 |
| ---- | -------- | ---- |
| 单卡 colocate 训练 + SGLang rollout（Qwen2.5-0.5B dense） | quick start E2E | 通过 |
| train→rollout 权重同步（IPC） | E2E | 通过 |
| FlashAttention 后端 + 精度门禁 | `--ci-test` | `kl_loss` = `ppo_kl` = 0.0，logprob 差 0.0142（M890P）/ 0.0126（810E）< 0.1 |
| KL loss / PPO clip / dynamic batch | E2E 指标 | 通过 |
| CPU 单测 + agent 套件（rollout/eval/recovery 等逻辑） | CI 106 例 | 106/106（M890P、810E） |
| 多卡 TP/PP/EP | 多卡 E2E | 通过 |
| MoE / DeepEP | MoE E2E | 通过 |
| cuda graph / EAGLE（MTP） | graph 回放 E2E | 通过 |

FP8/MXFP4、hicache、fault tolerance 等尚未在 PPU 上验证。

## 环境准备

从 Slime 仓库根目录构建镜像：

```bash
docker build -f docker/Dockerfile.ppu --network=host \
  -t slime:ppu-sdk2.2.1-torch2.13-py312 .
```

启动容器（示例用单张 PPU；多用卡就追加 `--device /dev/alixpu_ppuN` 并扩大 `CUDA_VISIBLE_DEVICES`）：

```bash
docker run --rm -it --privileged --shm-size=64g \
  --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=262144:262144 --init \
  --device /dev/alixpu --device /dev/alixpu_ctl --device /dev/alixpu_ppu0 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -v /path/to/models:/root/models -v /path/to/datasets:/root/datasets \
  slime:ppu-sdk2.2.1-torch2.13-py312 /bin/bash
```

`nofile` ulimit 要保留：否则 rollout 开始后 Ray 会因 `Too many open files` 退出。

## 模型与数据

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir /root/models/Qwen2.5-0.5B-Instruct
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
```

无法直连 Hugging Face 时设置 `HF_ENDPOINT=https://hf-mirror.com`。

## 训练

### 快速开始

运行单卡快速链路（1 rollout + 1 训练步 + 权重更新）：

```bash
cd /root/slime
MODEL_DIR=/root/models DATA_DIR=/root/datasets bash scripts/run-qwen2.5-0.5B-ppu.sh
```

成功运行以 `Job 'raysubmit_...' succeeded` 结束。首次 rollout 有一次 GEMM JIT 编译开销，之后复跑走缓存。

更大模型或多卡运行可修改该脚本：扩大 `CUDA_VISIBLE_DEVICES`、提高 `--actor-num-gpus-per-node`，并按其他启动脚本设置并行参数。