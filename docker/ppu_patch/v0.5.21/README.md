# PPU patch stack (SGLang v0.5.21)

Used by `docker/Dockerfile.ppu`, which keeps the official Dockerfile's software stack
and swaps in the flytiger PPU builds: the torch 2.13 / SDK 2.2.1 base image, SGLang
from `flytiger-eco/sglang-for-sail`, and prebuilt PPU kernel wheels from the flytiger
PyPI index.

That fork is the SGLang-on-PPU build, carrying PPU-tuned optimizations, so its tree
differs from the upstream SGLang that the community patches under
`docker/patch/v0.5.21/` target, and some hunks no longer apply cleanly. Rather than
forking the community patches, we patch the patch files: `*.fixup.patch` edit the
community patch files themselves before they are applied, hence **patch-in-patch**.
The adjusted patch files are then applied as-is to the fork tree.
`sglang-ppu-extra.patch` adds the one remaining SGLang fix the fork still needs, and
`slime.patch` holds the only Slime source changes: two added lines plus two test
timeout values.

```mermaid
flowchart TD
  A["Official Dockerfile for NV"] -->|swap in flytiger PPU builds| B["Base image (torch 2.13 / SDK 2.2.1)<br/>+ prebuilt PPU wheels"]

  F["sglang-for-sail v0.5.21<br/>SGLang on PPU, with PPU-tuned optimizations"]
  C["Slime's SGLang patches<br/>docker/patch/v0.5.21"] -->|"patch-in-patch: fixups edit these patch files to match the fork's drifted tree"| C2["fixed-up community patches"]
  C2 -->|applied as-is| FP["Patched sglang-for-sail"]
  F --> FP
  X["sglang-ppu-extra.patch<br/>residual import fix"] --> FP

  SL["Slime checkout"] -->|"slime.patch: two PPU-only Slime fixes"| SLP["Patched Slime"]
  MG["Megatron-LM checkout"] -->|"community Megatron patches, applied as-is"| MGP["Patched Megatron-LM"]

  B --> IMG["Dockerfile.ppu image"]
  FP --> IMG
  SLP --> IMG
  MGP --> IMG
```

## Versions

| Component | Version | Source |
| --------- | ------- | ------ |
| Slime | this checkout (`SLIME_COMMIT=local`) | [THUDM/slime](https://github.com/THUDM/slime) |
| SGLang | `0.5.21+v0.1.0` (`9bb44378`) | source [flytiger-eco/sglang-for-sail](https://github.com/flytiger-eco/sglang-for-sail) |
| sgl-kernel | `0.4.7+v0.1.0.ppu2.2.1` | flytiger PyPI (prebuilt wheel); source [flytiger-eco/sglang-for-sail](https://github.com/flytiger-eco/sglang-for-sail) |
| Megatron-LM | `ae76c60e` (core v0.20.0) | [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) |
| flash_attn / flash_attn_3 | `2.8.2+v1.0.0.ppu2.2.1` / `3.0.0+v1.0.0.ppu2.2.1` | flytiger PyPI; source [t-head/flash-attention-for-sail](https://github.com/t-head/flash-attention-for-sail) |
| FLA | `flash-linear-attention` + `fla-core` `0.5.2+v0.1.0.ppu2.2.0`, `pla==1.0.0` | flytiger PyPI; source [flash-linear-attention-for-sail](https://github.com/t-head/flash-linear-attention-for-sail/releases/tag/0.5.2%2Bv0.1.0) |
| torch_memory_saver | `4d525cf3` | [zhuzilin/torch_memory_saver](https://github.com/zhuzilin/torch_memory_saver) |
| base image | `pkg.flytiger-eco.com/docker_release/pytorch:pytorch:sdk2.2.1-2.13.0-ubuntu24.04-cuda13.0-py312-20261103` | flytiger docker registry, lookup from [here](https://www.flytiger-eco.com/download?businessType=DOCKER) |

More PyPI packages can be found at the [flytiger download
page](https://www.flytiger-eco.com/download?businessType=PIP).

## Files

`sglang*.patch.fixup.patch` are patch-in-patch: they edit the community SGLang patch
files themselves so those apply to the PPU `sglang-for-sail` tree.

| File | Purpose |
| ---- | ------- |
| `sglang.patch.fixup.patch` | Re-anchors `sglang.patch` hunks for the fork tree (chiefly `dsa_indexer.py`). |
| `sglang-pull_weights.patch.fixup.patch` | Fixes `http_server.py` context drift in `sglang-pull_weights.patch`. |
| `sglang-deterministic.patch.fixup.patch` | Drops two `deepep.py` hunks the fork already satisfies; moves the `align_fp8_quantization` hunks into `_DeepEPDispatcherImplLowLatency`. |
| `sglang-ppu-extra.patch` | Adds the `get_exec` import the deterministic `align_fp8` path needs. |
| `slime.patch` | IPC barrier before `ipc_collect()` to avoid race; rollout health probe 10 s -> 300 s in the quick-start cases, since the first-start JIT of deep_gemm and other kernels can exceed the default 10 s. |

The other four community SGLang patches and both Megatron patches apply without fixups.
Each patch is checked with `git apply --check`, and the patched trees are scanned for
conflict markers. Patching runs after the editable installs, so changing a patch only
rebuilds the last layers.

## Regenerating the fixups

When the community patches or `sglang-for-sail` move: apply the drifting community
patch to the fork tree with `git apply --3way` and resolve the conflict, then emit
`fixup = diff(original patch file, adjusted patch file)`. Re-run the build and the
quick-start gate afterwards.

## Scope and verification

PPU support is almost entirely external packaging: pure additions under `docker/`,
`docs/` and `scripts/`, with no Slime file touched in the repository. Slime's
accelerator abstraction already fits PPU as-is, so no new accelerator class is needed
either. The only Slime source change is `slime.patch`, applied at image build time:
two added lines (an IPC barrier before `ipc_collect()` in
`update_weight_from_tensor.py`) and two test timeout values raised from 10 s to 300 s.

Verified against Slime main @ `7acc8813` on Zhenwu M890P: the image builds with all
gates green, the Qwen2.5-0.5B quick start and the `--ci-test` FA precision gate pass,
and the CI `cpu-unittest` + `agent-test` suites pass 106/106 on the PPU image. The same
image was re-tested on 810E against this PR's tree: device smoke, `test_accelerator`
(25/25), the quick start, the `--ci-test` FA precision gate (logprob diff 0.0126) and
the same CI suites (106/106) pass.