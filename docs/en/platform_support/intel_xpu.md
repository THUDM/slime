# Intel XPU

This page explains how to run slime's SGLang rollout engines on Intel GPUs.

Tested hardware: Intel Arc Pro B70. Other GPUs supported by PyTorch XPU and SGLang's XPU backend (Arc, Data Center GPU Max) use the same image.

The tested setup runs **rollout only** on Intel GPUs. Training runs on a separate CUDA host, which sends updated weights to the XPU engines. Megatron training on XPU is not covered here.

## Accelerator selection

slime picks the `xpu` accelerator (`slime.utils.accelerator`) when `torch.xpu` is available and no CUDA device is present. CUDA has higher priority, so hosts with both keep using CUDA. Process groups use the `xccl` (oneCCL) backend.

Device visibility follows `ONEAPI_DEVICE_SELECTOR` (`level_zero:` terms, as exported by Ray) or `ZE_AFFINITY_MASK`.

These CUDA-only features are turned off on XPU: the int4 extension, NVML CPU affinity, SGLang fp8 utilities, and strict fp32 logits. bf16 support is read from `torch.xpu.is_bf16_supported()`.

## Environment Setup

Build the image (run from the root of the slime repository):

```bash
docker build -f docker/Dockerfile.xpu . -t slimerl/slime:xpu
```

The image uses the same SGLang commit and `docker/patch/${PATCH_VERSION}` patch stack as `docker/Dockerfile`, on PyTorch XPU and the Intel compute runtime. It includes `torch_memory_saver` built for XPU (for `release_memory_occupation` / `resume_memory_occupation`) and the NIXL Python package. Pass `--build-arg INSTALL_NIXL=0` to leave NIXL out.

Start the container:

```bash
docker run --rm -it \
  --device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128) \
  --ipc=host --network host \
  slimerl/slime:xpu /bin/bash
```

To pin a container to one card, pass only that card's `/dev/dri/card*` and `/dev/dri/renderD*` nodes instead of `/dev/dri`, or set `ZE_AFFINITY_MASK=<index>`.

## Launch a rollout engine

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --device xpu --tp 1 \
  --host 0.0.0.0 --port 30000
```

`--device xpu` is required.

## Connect from the trainer

Run the trainer on the CUDA host and attach the XPU engines as external rollout engines:

```bash
python train.py \
  --rollout-external-engine-addrs <xpu-host>:30000 \
  --update-weight-transport disk \
  --update-weight-disk-dir /shared/fs/full-updates \
  ...
```

NCCL cannot connect CUDA and XPU devices, so use a transport that does not need a shared collective group, such as `disk`: the trainer writes an HF checkpoint to a directory both hosts can see, and each engine reloads it with `update_weights_from_disk`. See [External Rollout Engines](../advanced/external-rollout-engines.md) for the options.
