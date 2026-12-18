# GCU (Enflame) Support

slime ships a built-in `gcu` accelerator backend for Enflame GCU devices.
The GCU runtime (`torch_gcu`) exposes devices through the `torch.cuda`
namespace, so device strings (`cuda:0`, ...) and the Megatron / SGLang code
paths are shared with the CUDA backend.

## Requirements

* A PyTorch runtime with the GCU backend attached, i.e. `torch` plus the
  matching `torch_gcu` wheel from the vendor release.
* ECCL collectives, installed together with the GCU runtime.
* A GCU-enabled Megatron-LM / TransformerEngine stack for training
  (follow the vendor migration notes; no slime-side patch is required).

## Environment variables

The GCU software stack is activated through environment variables. Set them
before launching training; they belong to the device runtime, not to slime.

| Variable | Value | Effect when unset |
| --- | --- | --- |
| `ENFLAME_ENABLE_AUTO_MIGRATION` | `1` | Vendor adaptation layer for Megatron / TransformerEngine is not loaded, `import megatron.core` fails |
| `ENFLAME_MIGRATION_ENABLE_SGLANG` | `1` | SGLang GCU adaptation is not loaded, rollout cannot start |
| `ENFLAME_MIGRATION_ENABLE_SGLANG_PATCHES` | `1` | SGLang patches are not applied |
| `ENFLAME_MIGRATION_SGLANG_OVERLAY` | path to the SGLang overlay | The overlay adapter is not loaded |
| `TORCHGCU_INDUCTOR_ENABLE` | `1` | Megatron's `jit_fuser` (`torch.compile`) raises `InductorError: AssertionError: Device gcu not supported` at the first `bias_dropout_add` |
| `ECCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` | the node's RDMA / host interface | Process groups cannot be created |
| `TORCHINDUCTOR_COMPILE_THREADS` | `1` | inductor compiles Triton kernels in forked worker processes, which the GCU runtime rejects (`Cannot re-initialize GCU in forked subprocess`) |
| `SGLANG_IS_FLASHINFER_AVAILABLE` | `false` | SGLang probes the CUDA-only `flashinfer` package on GCU |

## Selecting the backend

```bash
export SLIME_ACCELERATOR=gcu
```

The environment variable is optional: when `torch_gcu` is importable and a GCU
device is visible, auto-detection selects the backend as well.

`slime.utils.accelerator.get_accelerator()` then returns `GCUAccelerator`:

```python
from slime.utils import accelerator

accelerator.get_accelerator().name                 # "gcu"
accelerator.device_type()                          # "cuda"
accelerator.process_group_backend()                # "eccl"
accelerator.weight_update_backend()                # "eccl"
```

## Differences from the CUDA backend

* Collectives use ECCL instead of NCCL, including the process group used by
  the colocated actor-to-rollout weight update.
* NVML based affinity queries are unavailable, so `nvml_affinity` is disabled.
* CUDA-only optional kernels are not provided by the GCU stack and report
  `supports(...) is False`: `triton_kernels`, `sglang_fp8_utils`,
  `cuda_int4_extension`, `strict_fp32_logits`.
* Parameters are initialized on the device (`requires_cpu_initialization` is
  `False`).

## Model and Data

The same model and dataset as the CUDA and AMD tutorials:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir /root/Qwen3-4B-Instruct-2507
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/dapo-math-17k
```

## Weight Conversion

No slime-side change is needed beyond the backend: the model definition, the
parallel layout and the weight conversion are the same as on CUDA, because the
GCU TransformerEngine build keeps the fused parameter names used by Megatron's
TE spec.

```bash
cd /root/slime
source scripts/models/qwen3-4B-Instruct-2507.sh
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
   "${MODEL_ARGS[@]}" \
   --hf-checkpoint /root/Qwen3-4B-Instruct-2507 \
   --save /root/Qwen3-4B-Instruct-2507_torch_dist
```

## Training

`scripts/run-qwen3-4B-gcu.sh` is the GCU counterpart of
`scripts/run-qwen3-4B-amd.sh`: it sets the environment variables listed above
and the GCU-related flags (`--sglang-attention-backend torch_native`,
`--sglang-disable-cuda-graph`, `--no-offload-train`).

```bash
cd /root/slime
SLIME_DIR=/root MODEL_DIR=/root DATA_DIR=/root \
  bash scripts/run-qwen3-4B-gcu.sh
```

If you start from `scripts/run-qwen3-4B.sh` instead, remember that the CUDA
attention backends are not available on GCU and must be replaced by
`--sglang-attention-backend torch_native`.

## Status

Validated on 8× Enflame L600 with Qwen3-4B-Instruct-2507 and the GRPO example
(`dapo-math-17k`): SGLang rollout, colocated weight update over ECCL and the
Megatron training steps all run on the same commit that runs on H20.
