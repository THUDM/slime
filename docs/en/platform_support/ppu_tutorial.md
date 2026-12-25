# Zhenwu PPU (SAIL)

This tutorial explains how to run Slime on Zhenwu PPU (M890P / 810E) with the SAIL SDK.

Built on the SAIL software stack, PPU reuses Slime's existing accelerator backend and runs Slime without adding an accelerator class. The image keeps the official Dockerfile's dependency requirements, with the software stack swapped for flytiger's SAIL builds. For SGLang patches we use patch-in-patch, adjusting only the parts of Slime's SGLang patches that hit line-number drift or conflicts with the PPU SGLang tree. Only two PPU-specific fixes touch Slime's source. See [docker/ppu_patch/v0.5.21/README](https://github.com/THUDM/slime/blob/main/docker/ppu_patch/v0.5.21/README.md) for the adaptation and the patch stack.

## Verified features

Measured on Zhenwu M890P (Slime main @ `7acc8813`); single-card E2E, the precision gate, `test_accelerator` and the CI unit-test suites were re-verified on 810E with the same image:

| Feature | How verified | Result |
| ------- | ------------ | ------ |
| Single-card colocated training + SGLang rollout (Qwen2.5-0.5B dense) | quick-start E2E | pass |
| train→rollout weight sync (IPC) | E2E | pass |
| FlashAttention backend + precision gate | `--ci-test` | `kl_loss` = `ppo_kl` = 0.0, logprob diff 0.0142 (M890P) / 0.0126 (810E) < 0.1 |
| KL loss / PPO clip / dynamic batch | E2E metrics | pass |
| CPU unit + agent suites (rollout/eval/recovery logic) | CI, 106 cases | 106/106 (M890P, 810E) |
| Multi-card TP/PP/EP | multi-card E2E | pass |
| MoE / DeepEP | MoE E2E | pass |
| cuda graph / EAGLE (MTP) | graph-replay E2E | pass |

FP8/MXFP4, hicache and fault tolerance are not yet validated on PPU.

## Environment Setup

Build the image (run from the root of the Slime repository):

```bash
docker build -f docker/Dockerfile.ppu --network=host \
  -t slime:ppu-sdk2.2.1-torch2.13-py312 .
```

Start the container (one PPU; add `--device /dev/alixpu_ppuN` and widen `CUDA_VISIBLE_DEVICES` for more cards):

```bash
docker run --rm -it --privileged --shm-size=64g \
  --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=262144:262144 --init \
  --device /dev/alixpu --device /dev/alixpu_ctl --device /dev/alixpu_ppu0 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -v /path/to/models:/root/models -v /path/to/datasets:/root/datasets \
  slime:ppu-sdk2.2.1-torch2.13-py312 /bin/bash
```

Keep the `nofile` ulimit: Ray otherwise aborts with `Too many open files` once rollout starts.

## Model and Data

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir /root/models/Qwen2.5-0.5B-Instruct
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
```

If Hugging Face is unreachable, set `HF_ENDPOINT=https://hf-mirror.com`.

## Training

### Quick start

Run the single-card quick start (1 rollout + 1 training step + weight update):

```bash
cd /root/slime
MODEL_DIR=/root/models DATA_DIR=/root/datasets bash scripts/run-qwen2.5-0.5B-ppu.sh
```

A successful run ends with `Job 'raysubmit_...' succeeded`. The first rollout pays a one-time GEMM JIT compile cost; later runs reuse the cache.

For larger models or multi-card runs, adapt the script: widen `CUDA_VISIBLE_DEVICES`, raise `--actor-num-gpus-per-node`, and set the parallelism flags as in the other launch scripts.