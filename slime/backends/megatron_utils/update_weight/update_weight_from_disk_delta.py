from __future__ import annotations

import json
import logging
import os
import queue
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import ray
import safetensors.numpy
import torch
import torch.distributed as dist
import zstandard
from megatron.core import mpu
from ray.actor import ActorHandle

from slime.utils import accelerator
from slime.utils.disk_delta import NUM_WORKERS, checksum, overwrite_encode
from slime.utils.distributed_utils import get_gloo_group
from slime.utils.weight_sync import should_flush_cache

from ..hf_checkpoint_saver import _copy_hf_assets, _finalize_distributed_shards, _SafetensorShardWriter
from .update_weight_from_distributed import UpdateWeightFromDistributed

logger = logging.getLogger(__name__)

# Bound pinned staging to p95 tensor size in [1 MiB, 512 MiB] with a 4 GiB pool budget,
# so rare oversized tensors (e.g. embed_tokens / lm_head) do not trigger power-of-2
# host-allocator rounding across every slot.
_MIN_PINNED_SLOT_BYTES = 1 << 20
_MAX_PINNED_SLOT_BYTES = 512 << 20
_PINNED_POOL_BUDGET_BYTES = 4 << 30


def _choose_pinned_slot_bytes(sizes: Sequence[int]) -> int:
    """Pick a power-of-2 pinned slot size in [1 MiB, 512 MiB] covering p95 tensors."""
    positive = sorted(s for s in sizes if s > 0)
    if not positive:
        return 0
    p95 = positive[min(len(positive) - 1, (len(positive) * 95 - 1) // 100)]
    clamped = max(_MIN_PINNED_SLOT_BYTES, min(_MAX_PINNED_SLOT_BYTES, p95))
    return 1 << (clamped - 1).bit_length()


class UpdateWeightFromDiskDelta(UpdateWeightFromDistributed):
    """
    Delta weight sync over a shared filesystem. PP-src ranks diff each gathered HF tensor against
    a CPU snapshot of the previous sync and publish the changes as a canonical HF checkpoint dir;
    each engine's /pull_weights fans the apply out to every host it spans, then the engine reloads
    the patched local checkpoint via the ordinary update_weights_from_disk path. slime only ever
    talks to one endpoint per engine, so multi-node serving and external engines need nothing extra.
    Each new trainer or engine topology first publishes its current full weights, establishing
    the exact shared baseline before incremental updates begin.
    """

    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        model_name: str,
        quantization_config: dict[str, int | str | list[str]] | None,
    ) -> None:
        super().__init__(args, model, weights_getter, model_name=model_name, quantization_config=quantization_config)
        self.delta_dir = args.update_weight_disk_dir
        os.makedirs(self.delta_dir, exist_ok=True)
        self.delta_encoding = args.update_weight_delta_encoding
        self.checksum_algorithm = args.update_weight_delta_checksum
        self._snapshot: dict[str, np.ndarray] = {}
        self._needs_full_sync = True
        # Post-write hook: object-store-backed shared filesystems lack cross-host
        # read-after-write consistency, so written files need an explicit step
        # (e.g. uploading them to the backing object store) before the engines can see them.
        self._post_write_hook: Callable | None = None
        if args.custom_update_weight_post_write_path:
            from slime.utils.misc import load_function

            self._post_write_hook = load_function(args.custom_update_weight_post_write_path)

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        engine_parallel_configs: Sequence[Mapping[str, object]] | None = None,
    ) -> None:
        # The rollout_engine_lock the NCCL path uses isn't needed — the engine-side apply is
        # serialized by a per-host flock.
        if list(rollout_engines) != list(getattr(self, "rollout_engines", [])):
            self._needs_full_sync = True
        self.rollout_engines = rollout_engines
        self._is_pp_src_rank = (
            mpu.get_data_parallel_rank(with_context_parallel=True) == 0 and mpu.get_tensor_model_parallel_rank() == 0
        )

    def disconnect_rollout_engines(self) -> None:
        pass  # no NCCL groups to tear down

    @torch.no_grad()
    def update_weights(self) -> None:
        # Mark full sync needed until publication and reload finish; any mid-sync
        # failure (mkdir, partial snapshot update, or engine reload) then reseeds cleanly.
        full, self._needs_full_sync = self._needs_full_sync, True
        if full:
            # A failed update may have reached host-local checkpoints without
            # reaching GPU weights. Publish above every attempted disk version,
            # so pull() cannot mistake that stale local checkpoint for this one.
            version = [self.weight_version]
            if dist.get_rank() == 0:
                version[0] = max(
                    [self.weight_version]
                    + [
                        int(path.name[8:])
                        for path in Path(self.delta_dir).glob("weight_v*")
                        if path.name[8:].isdigit()
                    ]
                )
            dist.broadcast_object_list(version, src=0, group=get_gloo_group())
            self.weight_version = version[0]
        self.weight_version += 1
        self._version_dir = os.path.join(self.delta_dir, f"weight_v{self.weight_version:06d}")
        if self._is_pp_src_rank:
            os.makedirs(self._version_dir, exist_ok=True)
        if full:
            self._publish_full()
        else:
            self._publish()
        self._reload_engines()
        self._needs_full_sync = False
        self._record_metrics()

    def _publish_full(self) -> None:
        """Publish restored weights and seed deltas from those exact HF tensors."""
        path = Path(self._version_dir)
        if dist.get_rank() == 0:
            _copy_hf_assets(self.args.hf_checkpoint, path)
        self._snapshot.clear()
        writer = _SafetensorShardWriter(path, enabled=self._is_pp_src_rank)
        chunk_index = dist.get_rank()
        for chunks in (self._iter_non_expert_chunks(), self._iter_expert_chunks()):
            for chunk in chunks:
                tensors = [(name, tensor.detach().to(device="cpu", copy=True).contiguous()) for name, tensor in chunk]
                for name, tensor in tensors:
                    self._snapshot[name] = tensor.view(torch.uint8).numpy().reshape(-1)
                writer.write(tensors, chunk_index)
                chunk_index += dist.get_world_size()
            dist.barrier(group=get_gloo_group())
        _finalize_distributed_shards(path, writer.state())
        self.total_bytes = self.changed_bytes = self.wire_bytes = writer.total_size

    def _publish(self) -> None:
        """Encode this version's changed tensors (PP-src ranks), then write it as a canonical HF dir."""
        self._encode_delta()
        dist.barrier(group=get_gloo_group())
        self._write_delta_files()

    def _write_delta_files(self) -> None:
        """Write this rank's changed tensors as one canonical model-NNNNN.safetensors, and on rank
        0 the HF index. The sequential file numbers and the index are coordinated over gloo (small
        object gathers), not the filesystem — a non-POSIX shared filesystem may not surface one rank's writes to
        another until commit."""
        group = get_gloo_group()
        world, rank = dist.get_world_size(), dist.get_rank()

        # number the files sequentially across only the ranks that have one (no gaps)
        counts: list = [None] * world
        dist.all_gather_object(counts, int(bool(self._delta)), group=group)
        offset, total = sum(counts[:rank]), sum(counts)

        fname = None
        self.wire_bytes = 0
        if self._delta:
            fname = f"model-{offset:05d}-of-{total:05d}.safetensors"
            blob = safetensors.numpy.save(self._delta, metadata=self._checksums)
            self.wire_bytes = len(blob)
            _atomic_write(os.path.join(self._version_dir, fname), blob)

        maps: list = [None] * world
        dist.all_gather_object(maps, {name: fname for name in self._delta}, group=group)
        if rank == 0:
            index = {
                "metadata": {
                    "version": f"{self.weight_version:06d}",
                    "base_version": f"{self.weight_version - 1:06d}",
                    "delta_encoding": self.delta_encoding,
                    "compression_format": "zstd",
                    "checksum_format": self.checksum_algorithm,
                },
                "weight_map": {name: f for m in maps for name, f in m.items()},
            }
            _atomic_write(os.path.join(self._version_dir, "model.safetensors.index.json"), json.dumps(index).encode())
        dist.barrier(group=group)

    def _reload_engines(self) -> None:
        """Commit the published files, have each engine pull the delta onto every host it spans
        (checksum-verified), then reload the engines."""
        if self._post_write_hook is not None:
            self._post_write_hook(self.args, self._version_dir, list(self.rollout_engines))
        dist.barrier(group=get_gloo_group())
        if dist.get_rank() == 0:
            flush_cache = should_flush_cache(
                self.args.flush_cache_interval,
                self.weight_version,
                getattr(self.args, "update_weight_start_version", 0),
            )
            ray.get([engine.pull_weights.remote(self.weight_version) for engine in self.rollout_engines])
            ray.get(
                [
                    engine.pause_generation.remote(mode="abort" if flush_cache else "in_place")
                    for engine in self.rollout_engines
                ]
            )
            if flush_cache:
                ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
            ray.get(
                [
                    engine.update_weights_from_disk.remote(
                        model_path=self.args.update_weight_local_checkpoint_dir,
                        weight_version=str(self.weight_version),
                        flush_cache=flush_cache,
                    )
                    for engine in self.rollout_engines
                ]
            )
            ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

    def _iter_hf_tensors(self):
        """Yield (name, gathered HF tensor) for every param: base-class TP then EP gather passes."""
        for chunk_iter in (self._iter_non_expert_chunks(), self._iter_expert_chunks()):
            for hf_chunk in chunk_iter:
                yield from hf_chunk
            dist.barrier(group=get_gloo_group())

    def _encode_delta(self) -> None:
        """Diff each gathered HF tensor against the snapshot, keeping the changed ones (compressed)
        in self._delta with their checksums. The GPU->CPU gather is pipelined into a compute pool:
        the main loop copies one tensor to a pinned buffer and submits it; pool workers diff and
        compress in parallel (each is a few big GIL-releasing numpy/zstd calls)."""
        snapshot = self._snapshot
        self._delta: dict[str, np.ndarray] = {}  # changed tensor name -> compressed diff
        self._checksums: dict[str, str] = {}  # changed tensor name -> new-state checksum
        self.changed_bytes = self.total_bytes = 0

        slot_bytes = _choose_pinned_slot_bytes([int(v.nbytes) for v in snapshot.values()])
        free_q: queue.Queue = queue.Queue()
        pinned_bufs: list[torch.Tensor] = []
        if slot_bytes > 0:
            num_bufs = min(
                len(snapshot),
                max(4, min(2 * NUM_WORKERS, _PINNED_POOL_BUDGET_BYTES // slot_bytes)),
            )
            try:
                pinned_bufs = [torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(num_bufs)]
            except RuntimeError as e:  # low memlock limit or CPU-only runner
                logger.warning("pinned host buffers unavailable (%s); using pageable .cpu()", e)

        use_pinned = bool(pinned_bufs)
        selected_accelerator = accelerator.initialize_accelerator() if use_pinned else None
        use_async_d2h = (
            selected_accelerator is not None
            and selected_accelerator.supports("streams")
            and selected_accelerator.supports("events")
        )
        device = accelerator.current_device() if use_async_d2h else None
        d2h_stream = accelerator.new_stream() if use_async_d2h else None
        for buf in pinned_bufs:
            free_q.put((buf, accelerator.new_event() if use_async_d2h else None))

        def diff_and_compress(name, payload, nbytes, pinned):
            try:
                if pinned:
                    buf, ev = payload
                    if ev is not None:
                        ev.synchronize()
                    view = buf.numpy()[:nbytes]
                else:
                    view = payload

                old = snapshot[name]
                if self.delta_encoding == "xor":
                    diff = np.bitwise_xor(view, old)
                    changed = int(np.count_nonzero(diff))
                elif self.delta_encoding == "overwrite":
                    mask = view != old
                    changed = int(np.count_nonzero(mask))
                    diff = overwrite_encode(view, mask) if changed else None
                else:
                    raise ValueError(f"unknown delta encoding {self.delta_encoding!r}")

                if not changed:
                    return name, None, None, None, 0

                if pinned:
                    np.copyto(old, view)
                    target = old
                    new_to_store = None
                else:
                    target = view
                    new_to_store = view
            finally:
                if pinned:
                    free_q.put(payload)

            compressed = np.frombuffer(zstandard.ZstdCompressor(level=1).compress(diff), dtype=np.uint8)
            return name, new_to_store, compressed, checksum(self.checksum_algorithm, target), changed

        def collect(fut):
            name, new_to_store, compressed, digest, changed = fut.result()
            if new_to_store is not None:
                snapshot[name] = new_to_store
            if changed:
                self.changed_bytes += changed
                self._delta[name] = compressed
                self._checksums[name] = digest

        completed: queue.SimpleQueue = queue.SimpleQueue()
        inflight = 0

        def acquire_slot():
            nonlocal inflight
            while True:
                try:
                    return free_q.get(timeout=0.01)
                except queue.Empty:
                    # Drain completed futures so worker/initializer failures raise instead of
                    # deadlocking when pinned slot count < 2 * NUM_WORKERS.
                    while not completed.empty():
                        collect(completed.get_nowait())
                        inflight -= 1
                    if inflight == 0 and free_q.empty():
                        raise RuntimeError("pinned buffer pool exhausted with no inflight delta tasks") from None

        pool = ThreadPoolExecutor(
            max_workers=NUM_WORKERS,
            initializer=(lambda: accelerator.set_device(device)) if device is not None else None,
        )
        try:
            for name, tensor in self._iter_hf_tensors():
                flat = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
                nbytes = int(flat.numel())
                self.total_bytes += nbytes
                if nbytes == 0:
                    payload, pinned = np.empty(0, dtype=np.uint8), False
                elif flat.device.type == "cpu":
                    # Copy CPU inputs so workers never race with or alias caller-owned weights.
                    payload, pinned = flat.numpy().copy(), False
                elif use_pinned and nbytes <= slot_bytes:
                    item = acquire_slot()
                    buf, ev = item
                    if use_async_d2h:
                        d2h_stream.wait_stream(accelerator.current_stream())
                        with accelerator.stream(d2h_stream):
                            buf[:nbytes].copy_(flat, non_blocking=True)
                            ev.record(d2h_stream)
                        flat.record_stream(d2h_stream)
                    else:
                        buf[:nbytes].copy_(flat, non_blocking=False)
                    payload, pinned = item, True
                elif use_pinned:
                    # Stream tensors larger than one slot in chunks.
                    payload = np.empty(nbytes, dtype=np.uint8)
                    item = acquire_slot()
                    buf, ev = item
                    try:
                        if use_async_d2h:
                            d2h_stream.wait_stream(accelerator.current_stream())
                        for off in range(0, nbytes, slot_bytes):
                            end = min(off + slot_bytes, nbytes)
                            chunk_len = end - off
                            if use_async_d2h:
                                with accelerator.stream(d2h_stream):
                                    buf[:chunk_len].copy_(flat[off:end], non_blocking=True)
                                    ev.record(d2h_stream)
                                ev.synchronize()
                            else:
                                buf[:chunk_len].copy_(flat[off:end], non_blocking=False)
                            np.copyto(payload[off:end], buf.numpy()[:chunk_len])
                    finally:
                        free_q.put(item)
                    pinned = False
                else:
                    payload, pinned = flat.cpu().numpy(), False

                pool.submit(diff_and_compress, name, payload, nbytes, pinned).add_done_callback(completed.put)
                inflight += 1
                if inflight >= 2 * NUM_WORKERS:
                    collect(completed.get())
                    inflight -= 1
            for _ in range(inflight):
                collect(completed.get())
        finally:
            pool.shutdown()
            if d2h_stream is not None:
                d2h_stream.synchronize()

    def _record_metrics(self) -> None:
        """All-reduce the byte counts and record changed-fraction / wire size; the actor drains
        update_weight_metrics onto the step log."""
        counts = torch.tensor(
            [self.changed_bytes, self.total_bytes, self.wire_bytes],
            dtype=torch.int64,
            device=accelerator.current_device(),
        )
        dist.all_reduce(counts)
        changed, total, wire = counts.tolist()
        m = self.update_weight_metrics
        m["perf/update_weights_density"] = changed / max(total, 1)
        m["perf/update_weights_wire_bytes"] = wire
        if dist.get_rank() == 0:
            logger.info(
                "[disk delta v=%s] density=%.2f%% wire=%.2f GB",
                self.weight_version,
                100.0 * changed / max(total, 1),
                wire / 1e9,
            )


def _atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
