# NIXL Weight Sync

Non-colocated full-weight sync over [NIXL](https://github.com/ai-dynamo/nixl) (UCX/RDMA). The trainer
publishes, and each rollout engine pulls the weights straight out of trainer GPU memory. Nothing goes
through a shared checkpoint on disk. Trainer and engines can run on different hosts and different
accelerator vendors; the run below trains on NVIDIA and rolls out on Intel XPU.

## How it works

1. **Publish (trainer).** All ranks do the usual Megatron to HF conversion. Global rank 0 copies the HF
   tensors into persistent NIXL-registered GPU buckets, which are allocated once and rewritten in place
   every step. It then atomically writes `<--update-weight-nixl-dir>/v<N>.json` (schema below).
2. **Pull (rollout).** `RayTrainGroup` pauses every engine and calls `POST /nixl_update` on each engine's
   receiver at the same time. The receiver listens on the engine port plus `--update-weight-nixl-port-offset`.
   Each receiver RDMA-READs the buckets and loads them via the engine's `/update_weights_from_disk`.
3. **Verify.** slime checks that every engine reports weight version `N`, then continues generation,
   including after a failure. A failed receiver fails the training step, so stale weights are never used
   silently.

Index file (`v<N>.json`):

```text
{"version": 3, "agent_name": "...", "agent_meta": "<b64 NIXL agent metadata>", "mem_type": "VRAM",
 "xfer_descs": [[addr, len, dev_id], ...], "total_bytes": <sum of region lengths>,
 "tensors": [{"name": "model.embed_tokens.weight", "dtype": "bfloat16", "shape": [151936, 1024],
              "offset": 0, "nbytes": 311164928}, ...]}
```

`offset` indexes into the concatenation of the `xfer_descs` regions. An optional `crc32` is added with
`--update-weight-nixl-crc` (for debugging).

## Receiver

SGLang has no NIXL endpoint, so [`nixl_receiver.py`](nixl_receiver.py) is a small sidecar that runs
next to each engine. It needs `nixl` and `torch` on the rollout host. The engine must be able to read
`--shm-root`: use the same host, and share `/dev/shm` or use `--ipc host` in containers.

```bash
# next to an SGLang engine listening on :30000 (started with --admin-api-key "$KEY")
SLIME_SGLANG_ADMIN_API_KEY="$KEY" python examples/nixl_weight_sync/nixl_receiver.py \
    --engine-port 30000 --base-model /models/Qwen3-0.6B   # listens on :30100
```

- **Zero-copy (default):** the receiver preallocates a `model.safetensors` on tmpfs, mmaps it and
  registers it with NIXL. This happens once per tensor layout. Every later version is then READ directly
  into the file, so nothing has to be written afterwards. Two slots alternate, so the file the engine
  loaded last is never overwritten.
- **`--no-zero-copy`:** READ into a scratch buffer, then write a new safetensors file for each version.
  This is also used automatically when the index has a `crc32`.
- **Admin key:** if a key is configured, the receiver sends it to the engine. It also requires it on
  `/nixl_update`, and slime's `SGLangEngine.nixl_update` sends it.

To test a receiver without a trainer, use [`selftest_publisher.py`](selftest_publisher.py). It publishes
an HF checkpoint from a registered host buffer.

## Trainer flags

```bash
--update-weight-mode full \
--update-weight-transport nixl \
--update-weight-nixl-dir /shared/fs/nixl-index \
--update-weight-nixl-port-offset 100 \
--update-weight-nixl-num-buckets 1
```

- `--update-weight-nixl-dir`: required. Only the small index JSON is written here, and both sides must
  be able to read it.
- `--update-weight-nixl-num-buckets`: spreads the send buffer over N local GPUs of rank 0, to use more
  PCIe/NIC paths.
- `--update-weight-nixl-timeout`: maximum seconds per engine update (default 600).
- `--update-weight-nixl-crc`: debug only. Computes a crc32 over the whole buffer on every publish.

Not supported with `--colocate` or `--update-weight-mode delta`.

## Results

Qwen3-0.6B (bf16), GRPO, 3 steps. Trainer: 1x NVIDIA L40S. Rollout: 2 SGLang engines on 2 Intel Arc
Pro B70 (XPU) on another host, over UCX. Per-engine times; wall time is the slowest engine.

| transport | steady-state update wall | read | write | load |
|---|---|---|---|---|
| `disk` | ~12 s | — | — | — |
| `nixl --no-zero-copy` | 1.4–1.8 s | — | — | — |
| `nixl` (zero-copy) | **0.71–0.78 s** | 0.105 s (11.3 GB/s) | 0.005 s | 0.36–0.66 s |

Trainer-side publish takes 0.02 s after the first step; the first step takes 2.8 s, which includes
allocating and registering the buckets. The first two versions also pay 1.3–2.0 s each for receiver
slot setup. `train_rollout_logprob_abs_diff` matched the copy path (0.0174 / 0.0164 / 0.0183), so the
engines serve the trained weights.
