# Docker images and releases

Stable and nightly images use the same Dockerfile. Each build records its
SGLang, Megatron and dependency revisions below.

- Stable images carry an explicit Slime release version, such as `v0.4.0-cu130`.
- Nightly builds use `nightly-dev-<date><suffix>-cu130`. The release command
  updates both `latest-cu130` and `latest` to the CUDA 13 build.
- Existing CUDA 12 images and their versioned patch directories remain available
  for older environments. New builds use CUDA 13.

Current build configuration:

- sglang v1.0.0 (168f85b3a1d85935da845cef2dd7fdd777329db1), Megatron Core v0.20.0 (ae76c60e6c35d913867d6dd7bad0f30b128b54e7)
- Base: `lmsysorg/sglang:v1.0.0` (Python 3.12, CUDA 13, PyTorch 2.14.1), patches from `docker/patch/v1.0.0`.
- Build version: see `docker/version.txt`. See [Upgrading to SGLang v1.0.0](#upgrading-to-sglang-v100).

Previous build configurations:

- sglang v0.5.21 (e00930c5489053f26d86b179cee0d087f846acbb), Megatron Core v0.20.0 (ae76c60e6c35d913867d6dd7bad0f30b128b54e7), base `lmsysorg/sglang:v0.5.21` (CUDA 13.0.3, PyTorch 2.13.0), patches in `docker/patch/v0.5.21`.
- sglang v0.5.15.post1 (0b3bb0cbe31873994c9f989fddfe2f87ca839fdd), megatron dev 1dcf0dafa884ad52ffb243625717a3471643e087
- sglang v0.5.13 (28b095c01005d4a3a2a5b637b7d028b07fba31b2), megatron dev 1dcf0dafa884ad52ffb243625717a3471643e087
- sglang v0.5.12.post1 (5a15cde858ea09b77116212a39356f2fc51b8584), megatron dev 1dcf0dafa884ad52ffb243625717a3471643e087
- sglang v0.5.10.post1 (7c35342c10e201899e22fe2972d40e60da19ff3e), megatron dev 1dcf0dafa884ad52ffb243625717a3471643e087
- sglang v0.5.9 (bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2), megatron dev 3714d81d418c9f1bca4594fc35f9e8289f652862
- sglang v0.5.7 nightly-dev-20260107-dce8b060 (dce8b0606c06d3a191a24c7b8cbe8e238ab316c9), megatron dev 3714d81d418c9f1bca4594fc35f9e8289f652862
- sglang v0.5.6 nightly-dev-20251208-5e2cda61 (5e2cda6158e670e64b926a9985d65826c537ac82), megatron v0.14.0 (23e00ed0963c35382dfe8a5a94fb3cda4d21e133)
- sglang v0.5.5.post1 (303cc957e62384044dfa8e52d7d8af8abe12f0ac), megatron v0.14.0 (23e00ed0963c35382dfe8a5a94fb3cda4d21e133)
- sglang v0.5.0rc0-cu126 (8ecf6b9d2480c3f600826c7d8fef6a16ed603c3f), megatron 48406695c4efcf1026a7ed70bb390793918dd97b

Build locally without publishing:

```bash
cd docker
just build
```

Or from the repository root:

```bash
docker build -f docker/Dockerfile . -t slimerl/slime:nightly-dev-20261016b-cu130
```

The local checkout is installed into the image. The existing
`--build-arg SLIME_COMMIT=<revision>` option selects a remote Slime revision.
`SGLANG_IMAGE` and `SGLANG_IMAGE_TAG` can select a custom base; its source must
match `PATCH_VERSION` unless `ENABLE_SGLANG_PATCH=0` is set.

Existing CUDA graph, NSA and Mamba option names remain accepted in Slime's CLI
and per-server YAML overrides. Legacy weight-update endpoints remain available
alongside SGLang's explicit begin/end update sessions, including bucket updates,
`post_process_weights`, and `disable_draft_model` for target-only tensor updates.

Publishing is a separate action: `cd docker && just release` builds and pushes
`<version>-cu130`, `latest-cu130`, and `latest`. `just release-cu13` remains an
alias. The version comes from `docker/version.txt`.

## Upgrading to SGLang v1.0.0

The Dockerfile now defaults to `SGLANG_IMAGE_TAG=v1.0.0` and
`PATCH_VERSION=v1.0.0`. To keep building the previous stack, pass
`--build-arg SGLANG_IMAGE_TAG=v0.5.21 --build-arg PATCH_VERSION=v0.5.21`.

What `docker/patch/v1.0.0` contains:

- The SGLang patches (`sglang*.patch`), ported to SGLang v1.0.0 and applied in
  the order listed in the Dockerfile.
- `megatron.patch`, identical to the `v0.5.21` one, and
  `megatron-sglang-aligned.patch`. When the installed SGLang has the fused
  batch-invariant add+RMSNorm kernel, the latter makes the trainer compute the
  residual-add RMSNorm with that kernel's arithmetic, so training matches the
  rollout in batch-invariant mode; otherwise it keeps the previous arithmetic.

`docker/patch/latest/` holds the same patch stack.

### Migrating from the SGLang 0.5 image

1. **Data-parallel attention.** SGLang 1.0 removes `--enable-dp-attention`; `dp_size`
   now counts model replicas.

   | Before | After |
   |---|---|
   | `--sglang-enable-dp-attention --sglang-dp-size N` | `--sglang-attn-dp-size N` |

   In `--sglang-config` YAML and `sglang_overrides`, replace
   `enable_dp_attention: true` and `dp_size: N` with `attn_dp_size: N`.
2. **CUDA graph switch.** `--sglang-disable-cuda-graph` is removed. Use
   `--sglang-disable-decode-cuda-graph --sglang-disable-prefill-cuda-graph`.
3. **Tool-call parser name.** The `qwen25` and `glm45` parser names are
   removed; use `qwen` and `glm`, which SGLang 0.5.21 also accepts.
4. **Other removed options.** SGLang 1.0 stops at startup on options that were
   deprecated in 0.5 and names the replacement. See the
   [SGLang v1.0.0 release notes](https://github.com/sgl-project/sglang/releases/tag/v1.0.0).
   The Slime CLI still accepts these older names and maps them to their
   SGLang 1.0 equivalents: `--sglang-cuda-graph-max-bs`, `--sglang-cuda-graph-bs`,
   `--sglang-piecewise-cuda-graph-tokens`, `--sglang-piecewise-cuda-graph-max-tokens`,
   `--sglang-nsa-prefill-backend`, `--sglang-nsa-decode-backend`,
   `--sglang-mamba-scheduler-strategy`, `--sglang-fp8-gemm-runner-backend`,
   `--sglang-fp4-gemm-runner-backend`, `--sglang-enable-breakable-cuda-graph` and
   `--sglang-disable-piecewise-cuda-graph`.
5. **API keys.** SGLang 1.0 serves weight updates, memory release/resume,
   pause/continue and profiling only with a separate admin key, and answers 403
   when the server has none.
   - For servers Slime launches, nothing is required: Slime generates
     `--sglang-api-key` and `--sglang-admin-api-key` for the run. To choose your
     own, pass the flags or set `SGLANG_ADMIN_API_KEY`. The two keys must differ.
     This includes servers registered with a router given by `--sglang-router-ip`.
   - With `--rollout-external`, start the servers with `--api-key` and
     `--admin-api-key` and pass the same values to Slime. Slime cannot set keys
     on servers it did not start.
   - Custom rollout or reward code that calls the router or a worker directly
     must send an `Authorization` header: use `router_auth_headers(args)` for
     requests through the router and `sglang_auth_headers(args, "/route")` for
     direct worker calls, both from `slime.utils.sglang_auth`. Admin routes
     need the admin key.
   - A restarted trainer re-attaches to running servers with their existing
     keys; a different key is rejected.
   - `--sglang-disable-api-key-generation` is for local debugging only.
6. **Custom patches.** Patches maintained on top of `docker/patch/<version>`
   must be rebased onto `docker/patch/v1.0.0`.

## CUDA 13 on older drivers

The image includes `cuda-compat-13-0` (580.178.04). At container startup, Slime
prepends its user-space driver libraries to `LD_LIBRARY_PATH` on driver
branches 535, 550, 565, 570 and 575. Driver 580 and newer use the host libraries.
This does not install a kernel driver or change the host.

NVIDIA lists CUDA 13.0 forward compatibility for these older driver branches
on supported data-center GPUs (including Hopper). See the
[forward compatibility matrix](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html).
The `CUDA Version` printed by `nvidia-smi` describes the host driver; it does
not need to change to 13.0 when compatibility is active.

Run commands through the image's default entrypoint:

```bash
docker run --rm --gpus all --ipc=host slimerl/slime:nightly-dev-20261016b-cu130 \
  python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device="cuda"))'
```

`SLIME_CUDA_COMPAT=auto` is the default; `1` forces the compatibility libraries
and `0` disables them. `SLIME_CUDA_COMPAT_PATH` overrides their location.
`docker exec` and a replaced `--entrypoint` bypass startup environment changes;
source `/opt/slime/cuda-compat.sh` before launching Python in that case.
`build_conda.sh` extracts the same package into the environment and enables it
on activation. Hardware-dependent features still need validation on the target
host: run the PD/Mooncake test with the intended driver and GPUs.

## Pinned components

The following components are pinned in the image:

- Megatron-LM / NVIDIA Megatron Core `0.20.0` (`dev`)
  (`ae76c60e6c35d913867d6dd7bad0f30b128b54e7`), plus
  `docker/patch/<version>/megatron.patch` and `megatron-sglang-aligned.patch`.
  The `latest`, `v0.5.21` and `v1.0.0` patches refresh all HybridDeviceOptimizer copies
  after model checkpoint loading, including parameters that are already FP32
  and offloaded to CPU. This prevents the first optimizer step from replacing
  loaded GLM5-next mHC/KDA parameters with their initial values. Optimizer-state
  restore uses the same complete parameter mapping, avoiding a KeyError for
  already-FP32 parameters when resuming training.
- Transformer Engine `2.18.0`: the official CUDA core wheel matching the base
  image, with PyTorch bindings compiled locally. Optional NCCL EP bindings are
  disabled; Slime uses DeepEP.
- NCCL runtime `2.30.7`, installed after dependency resolution.
- NumPy `2.3.5` and SciPy `1.18.1`, matching the base image and CuPy's CUDA 13 wheel.
- Mooncake transfer engine for CUDA 13 `0.3.11.post1`, replacing the base
  image's `0.3.14`. `0.3.13` reports success while delivering corrupt RDMA
  payloads after KV memory is unloaded and remapped; `0.3.11.post1` is the
  version the memory re-registration regression and GLM colocated PD tests
  validate.
- Flash Linear Attention `0.5.2`.
- FlashAttention 4 from the SGLang base, FlashAttention 3 `3.0.0` from the
  PyTorch CUDA 13 index for Hopper MLA/context-parallel training, and TileLang `0.1.12`.
  CUDA 13 uses the FLA GDN backend; FlashQLA's older TileLang pin is omitted.
- torch_memory_saver `bdab8c55f490a00a746ec34e301391617f5ca878` from
  `zhuzilin/torch_memory_saver`, rebuilt with CUDA hooks, registered-host and pageable-host
  memory fallback for failed pinned CPU backup allocations.
- Apex `10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4`, rebuilt with C++ and CUDA
  extensions for fused weight gradients and GLM RoPE.
- sgl-router `0.3.2`, using the `zhuzilin/sgl-router` fork wheel from release
  `v0.3.2-9daabcd`.
- SGLang DeepGEMM `0.2.0` (`8965e4a5cded4041c8dbbe8d35b0be31fd8da90b`) from
  `zhuzilin/DeepGEMM`, retaining the batch-invariant APIs from the Slime fork.
- SGLang kernel from the base image (`0.4.11` in `lmsysorg/sglang:v1.0.0`).
- DeepEP `6845ffd9d59126ec0030c13e0e155935a61e5b5a` from the
  `zhuzilin/DeepEP` `align_fp8_quantization` branch (GLM-5 low-latency alignment).
  This v1 fork replaces the upstream `sgl-deep-ep` wheel; DeepEP v2 is not included.
  `--moe-a2a-backend deepep` selects v1, while v2 requires the separate
  `deepep_v2` backend. Slime's GLM alignment uses
  v1 on both the SGLang and Megatron sides.

Native extensions default to Hopper/Blackwell (`9.0 10.0 10.3`).
For a non-default DeepEP GPU architecture list, pass
`--build-arg DEEPEP_CUDA_ARCH_LIST='<torch arch list>'`.
