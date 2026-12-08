from __future__ import annotations

import base64
import json
import logging
import os
import socket
import time
import zlib
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch
import torch.distributed as dist
from ray.actor import ActorHandle

from slime.utils.distributed_utils import get_gloo_group

logger = logging.getLogger(__name__)

_ALIGN = 256
# unique per trainer process so a restart never collides with a receiver's cached remote agent
_AGENT_NAME = f"slime-trainer-{socket.gethostname()}-{os.getpid()}-{int(time.time())}"


def _align(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


class UpdateWeightFromNixl:
    """Full-weight sync over NIXL (UCX/RDMA): trainer publishes, engines pull.

    Every rank takes part in the Megatron->HF conversion exactly as the disk path
    (`save_hf_model_to_path`) does; only global rank 0 converts and keeps the HF tensors.
    Rank 0 copies them into persistent NIXL-registered GPU bucket(s) and atomically writes
    ``<--update-weight-nixl-dir>/v<N>.json``:

        {version, agent_name, agent_meta (b64), mem_type, xfer_descs [[addr,len,devId],...],
         total_bytes, tensors [{name,dtype,shape,offset,nbytes}], crc32 (only with --update-weight-nixl-crc)}

    ``offset`` indexes into the concatenation of the xfer_descs regions. RayTrainGroup then
    pauses the engines, has every engine's receiver READ the buckets concurrently and continues.
    The buckets are rewritten in place by the next update; that is safe because the next
    update only starts after RayTrainGroup has received every receiver's reply.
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
        self.args = args
        self.model = model
        self.weights_getter = weights_getter
        self.model_name = model_name
        self.quantization_config = quantization_config
        # must match RayTrainGroup._disk_weight_version (also re-set by create_weight_updater)
        self.weight_version = getattr(args, "update_weight_start_version", 0)
        self.update_weight_metrics: dict[str, float] = {}
        self.rollout_engines: Sequence[ActorHandle] = []
        self.rollout_engine_lock: ActorHandle | None = None
        # rank-0 state, created on the first update
        self._agent = None
        self._buckets: list[torch.Tensor] = []
        self._layout: dict[str, tuple[int, int, int]] | None = None  # name -> (bucket, bucket_offset, nbytes)
        self._index: list[dict] | None = None

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        engine_parallel_configs: Sequence[Mapping[str, object]] | None = None,
    ) -> None:
        self.rollout_engines = rollout_engines
        self.rollout_engine_lock = rollout_engine_lock

    def disconnect_rollout_engines(self) -> None:
        return

    def pop_metrics(self) -> dict[str, float]:
        out, self.update_weight_metrics = self.update_weight_metrics, {}
        return out

    # ------------------------------------------------------------------ conversion
    def _hf_chunks(self):
        """Yield HF (name, tensor) chunks on rank 0 ([] on other ranks); all ranks must iterate."""
        from .common import named_params_and_buffers
        from .hf_weight_iterator_direct import HfWeightIteratorDirect

        is_rank0 = dist.get_rank() == 0
        it = HfWeightIteratorDirect(
            args=self.args,
            model=self.model,
            model_name=self.model_name,
            quantization_config=self.quantization_config,
            transform_ue8m0=False,
        )
        local = dict(named_params_and_buffers(self.args, self.model))
        yield from it.get_hf_weight_chunks(
            local,
            progress_desc="Pack HF weights for update via NIXL",
            should_convert_chunk=lambda _idx: is_rank0,
        )

    # ------------------------------------------------------------------ rank-0 buffers
    def _build(self, sizes: list[tuple[str, torch.dtype, tuple, int]]) -> None:
        from nixl._api import nixl_agent, nixl_agent_config

        n_dev = max(torch.cuda.device_count(), 1)
        n = max(1, min(self.args.update_weight_nixl_num_buckets, n_dev))
        if n != self.args.update_weight_nixl_num_buckets:
            logger.warning(
                "NIXL: %d bucket(s) requested, only %d GPU(s) visible; using %d",
                self.args.update_weight_nixl_num_buckets,
                n_dev,
                n,
            )
        cur = torch.cuda.current_device()
        devs = [cur] + [d for d in range(n_dev) if d != cur][: n - 1]
        fill = [0] * n
        layout = {}
        for name, _dtype, _shape, nb in sorted(sizes, key=lambda x: -x[3]):  # greedy size balance
            b = min(range(n), key=lambda i: fill[i])
            off = _align(fill[b])
            layout[name] = (b, off, nb)
            fill[b] = off + nb
        self._buckets = [
            torch.empty(_align(max(f, 1)), dtype=torch.uint8, device=f"cuda:{d}")
            for f, d in zip(fill, devs, strict=True)
        ]
        self._agent = nixl_agent(_AGENT_NAME, nixl_agent_config(backends=["UCX"]))
        for b in self._buckets:
            self._agent.register_memory(b)
        base = [sum(b.numel() for b in self._buckets[:i]) for i in range(n)]
        self._layout = layout
        self._index = [
            {
                "name": name,
                "dtype": str(dtype).removeprefix("torch."),
                "shape": list(shape),
                "offset": base[layout[name][0]] + layout[name][1],
                "nbytes": nb,
            }
            for name, dtype, shape, nb in sizes
        ]
        logger.info(
            "NIXL: registered %d bucket(s) %s on cuda:%s for %d tensors (%.3f GB)",
            n,
            [b.numel() for b in self._buckets],
            devs,
            len(sizes),
            sum(fill) / 1e9,
        )

    def _copy_in(self, name: str, t: torch.Tensor) -> None:
        b, off, nb = self._layout[name]
        src = t.detach().contiguous().view(-1).view(torch.uint8)
        if src.numel() != nb:
            raise RuntimeError(f"NIXL: tensor {name} changed size ({src.numel()} != {nb} bytes)")
        self._buckets[b][off : off + nb].copy_(src, non_blocking=True)

    def _publish(self, version: int) -> str:
        for b in self._buckets:
            torch.cuda.synchronize(b.device)
        meta = {
            "version": version,
            "agent_name": _AGENT_NAME,
            "agent_meta": base64.b64encode(self._agent.get_agent_metadata()).decode(),
            "mem_type": "VRAM",
            "xfer_descs": [[b.data_ptr(), b.numel(), b.device.index] for b in self._buckets],
            "total_bytes": sum(b.numel() for b in self._buckets),
            "tensors": self._index,
            "time": time.time(),
        }
        if self.args.update_weight_nixl_crc:
            c = 0
            for b in self._buckets:
                c = zlib.crc32(b.cpu().numpy().tobytes(), c)
            meta["crc32"] = c
        d = Path(self.args.update_weight_nixl_dir)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"v{version}.json"
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(meta, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        old = d / f"v{version - 2}.json"  # keep the previous index for debugging only
        if old.exists():
            old.unlink()
        return str(path)

    # ------------------------------------------------------------------ main entry
    @torch.no_grad()
    def update_weights(self) -> None:
        self.weight_version += 1
        is_rank0 = dist.get_rank() == 0
        start = time.time()
        error = None
        try:
            if is_rank0 and self._layout is None:
                # first sync: stage on CPU to learn the layout, then allocate + register once
                staged = []
                for chunk in self._hf_chunks():
                    staged.extend((n, t.detach().to("cpu", copy=True)) for n, t in chunk)
                    del chunk
                self._build([(n, t.dtype, tuple(t.shape), t.numel() * t.element_size()) for n, t in staged])
                for n, t in staged:
                    self._copy_in(n, t)
                seen = {n for n, _ in staged}
                del staged
            else:
                seen = set()
                for chunk in self._hf_chunks():
                    if is_rank0:
                        for n, t in chunk:
                            if n not in self._layout:
                                raise RuntimeError(f"NIXL: unexpected new tensor {n}")
                            self._copy_in(n, t)
                            seen.add(n)
                    del chunk
            if is_rank0:
                missing = set(self._layout) - seen
                if missing:
                    raise RuntimeError(f"NIXL: {len(missing)} tensors missing this sync, e.g. {sorted(missing)[:3]}")
                path = self._publish(self.weight_version)
                logger.info("NIXL: published %s in %.2fs", path, time.time() - start)
        except Exception as e:  # make every rank fail together instead of hanging in the barrier
            error = repr(e)
            logger.exception("NIXL weight publish failed")
        errs = [error]
        if dist.is_initialized():
            errs = [None] * dist.get_world_size(group=get_gloo_group())
            dist.all_gather_object(errs, error, group=get_gloo_group())
        bad = [e for e in errs if e]
        if bad:
            raise RuntimeError(f"NIXL weight publish failed for version {self.weight_version}: {bad[0]}")
        self.update_weight_metrics["perf/update_weights_nixl_publish_time"] = time.time() - start
        # The engine-side READ is orchestrated by RayTrainGroup._reload_rollout_weights_via_nixl.
