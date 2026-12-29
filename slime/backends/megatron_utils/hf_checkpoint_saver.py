import json
import logging
import math
import os
import queue
import shutil
import threading
from pathlib import Path
from typing import Any

import torch

from slime.utils import accelerator

logger = logging.getLogger(__name__)

_HF_WEIGHT_FILE_NAMES = {
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
}
_HF_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack")


def save_hf_model_to_path(
    args,
    output_dir: str | Path,
    model,
    *,
    model_name: str | None = None,
    quantization_config: dict[str, Any] | None = None,
    progress_desc: str = "Save HF checkpoint",
) -> None:
    """Save a Megatron model as an HF safetensors checkpoint."""
    path = Path(output_dir)
    hf_checkpoint = Path(args.hf_checkpoint).resolve()
    save_path = path.resolve()
    if hf_checkpoint == save_path:
        raise ValueError("HF save output path must not point to the same directory as --hf-checkpoint")
    if not hf_checkpoint.is_dir():
        raise ValueError(
            f"--hf-checkpoint must be a local directory when saving raw HuggingFace weights: {args.hf_checkpoint}"
        )

    import torch.distributed as dist

    from slime.utils.model_config import load_hf_config

    from .megatron_to_hf.qwen3_5 import Qwen3_5RoutedExpertPacker, should_pack_qwen3_5_routed_experts

    is_save_rank = _is_global_rank_zero()

    setup_error = None
    if is_save_rank:
        try:
            logger.info("Saving model in HuggingFace format to %s", path)
            path.mkdir(parents=True, exist_ok=True)
            _clear_existing_hf_weights(path)
            _copy_hf_assets(args.hf_checkpoint, path)
        except Exception as e:
            setup_error = repr(e)

    _raise_if_rank_zero_failed("prepare raw HuggingFace save directory", setup_error)

    metadata_error = None
    payload: list[Any] = [None]
    if model_name is not None:
        payload = [(model_name, quantization_config)]
    else:
        if is_save_rank:
            try:
                hf_config = load_hf_config(args.hf_checkpoint, trust_remote_code=True)
                payload = [
                    (
                        type(hf_config).__name__.lower() if args.model_name is None else args.model_name,
                        getattr(hf_config, "quantization_config", None),
                    )
                ]
            except Exception as e:
                metadata_error = repr(e)
        _raise_if_rank_zero_failed("load HuggingFace conversion metadata", metadata_error)

    if dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    model_name, quantization_config = payload[0]

    megatron_local_weights, hf_weight_iterator = _create_hf_weight_iterator(
        args=args,
        model=model,
        model_name=model_name,
        quantization_config=quantization_config,
    )
    num_save_nodes, save_node_rank, is_writer_rank, writer_ranks = _get_node_save_layout(args)
    if is_save_rank:
        logger.info(
            "Raw HuggingFace save will write shards from %d node writer rank(s): %s",
            num_save_nodes,
            writer_ranks,
        )

    writer = _SafetensorShardWriter(path, enabled=is_writer_rank)
    # Across node writers, alternate ownership by (layer_idx + offset) % num_save_nodes
    # so only one node writer allocates and writes each multi-GiB 3D expert tensor.
    # For num_save_nodes >= 3 each single layer uses two writers, while consecutive
    # layers rotate evenly across all node writers.
    expert_packer = (
        Qwen3_5RoutedExpertPacker(
            args.num_experts,
            owns_tensor=lambda layer_idx, fused_name: (
                (layer_idx + (0 if fused_name == "gate_up_proj" else 1)) % num_save_nodes == save_node_rank
            ),
        )
        if is_writer_rank and should_pack_qwen3_5_routed_experts(args, model_name, quantization_config)
        else None
    )
    pending_write = None
    local_error: Exception | None = None

    # Completed 3D expert tensors already reside in dedicated CPU buffers, so
    # serialize them on a bounded background thread while subsequent chunks run
    # GPU collectives instead of blocking other ranks at the next chunk gather.
    expert_write_queue: queue.Queue[tuple[int, list[tuple[str, torch.Tensor]]] | None] | None = None
    expert_write_thread: threading.Thread | None = None
    expert_write_error: list[Exception] = []
    if expert_packer is not None:
        expert_write_queue = queue.Queue(maxsize=2)

        def _drain_expert_shards() -> None:
            assert expert_write_queue is not None
            while True:
                item = expert_write_queue.get()
                if item is None:
                    return
                if expert_write_error:
                    continue
                shard_idx, tensors = item
                try:
                    writer.write(tensors, shard_idx=shard_idx)
                except Exception as exc:
                    expert_write_error.append(exc)

        expert_write_thread = threading.Thread(target=_drain_expert_shards, daemon=True)
        expert_write_thread.start()

    def _record_local_error(exc: Exception) -> None:
        nonlocal local_error
        if local_error is None:
            local_error = exc

    # Non-expert shards use `chunk_idx * num_save_nodes + save_node_rank`, while
    # background 3D expert shards reserve an independent slot via `2 * chunk_idx + 1`
    # so shard indices remain globally unique across chunks and node writers.
    shard_stride = 2 if expert_packer is not None else 1

    try:
        for chunk_idx, hf_named_tensors in enumerate(
            hf_weight_iterator.get_hf_weight_chunks(
                megatron_local_weights,
                progress_desc=progress_desc,
                # Megatron-to-HF conversion is stateful for some parameters.  For
                # example, q_a_proj and kv_a_proj can land in adjacent chunks but
                # must be emitted together for SGLang compatibility.  Every node
                # writer therefore has to observe every chunk so that pairs can
                # cross chunk boundaries.  Writers still only persist their
                # modulo-assigned shards below; non-writer ranks skip conversion.
                should_convert_chunk=lambda _idx: is_writer_rank,
            )
        ):
            if local_error is not None or expert_write_error:
                del hf_named_tensors
                continue

            owns_chunk = is_writer_rank and chunk_idx % num_save_nodes == save_node_rank
            completed_experts: list[tuple[str, torch.Tensor]] = []
            if expert_packer is not None:
                try:
                    packed_tensors = expert_packer.pack(hf_named_tensors)
                except Exception as exc:
                    _record_local_error(exc)
                    del hf_named_tensors
                    continue
                hf_named_tensors = []
                for name, tensor in packed_tensors:
                    if tensor.ndim == 3 and name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                        completed_experts.append((name, tensor))
                    elif owns_chunk:
                        hf_named_tensors.append((name, tensor))
            elif not owns_chunk:
                hf_named_tensors = []

            if completed_experts and expert_write_queue is not None:
                expert_shard_idx = (2 * chunk_idx + 1) * num_save_nodes + save_node_rank
                expert_write_queue.put((expert_shard_idx, completed_experts))

            if hf_named_tensors:
                shard_idx = (shard_stride * chunk_idx) * num_save_nodes + save_node_rank
                pending_write = (shard_idx, hf_named_tensors)
            del hf_named_tensors

            if (chunk_idx + 1) % num_save_nodes == 0:
                try:
                    pending_write = _write_pending_chunk(writer, pending_write)
                except Exception as exc:
                    _record_local_error(exc)
                    pending_write = None

        if local_error is None and expert_packer is not None:
            try:
                expert_packer.verify_complete()
            except Exception as exc:
                _record_local_error(exc)
        if local_error is None:
            try:
                pending_write = _write_pending_chunk(writer, pending_write)
            except Exception as exc:
                _record_local_error(exc)
    finally:
        if expert_write_queue is not None and expert_write_thread is not None:
            expert_write_queue.put(None)
            expert_write_thread.join()
            if expert_write_error:
                _record_local_error(expert_write_error[0])

    state = writer.state()
    if local_error is not None:
        if not (dist.is_available() and dist.is_initialized()):
            raise local_error
        state["error"] = f"{type(local_error).__name__}: {local_error}"
    _finalize_distributed_shards(path, state)

    if is_save_rank:
        logger.info("Successfully saved HuggingFace model to %s", path)


class _SafetensorShardWriter:
    def __init__(self, path: Path, *, enabled: bool) -> None:
        self.path = path
        self.enabled = enabled
        self.total_size = 0
        self.weight_map: dict[str, str] = {}
        self.shard_files: list[str] = []
        self._lock = threading.Lock()

    def write(self, named_tensors, shard_idx: int) -> None:
        if not self.enabled:
            return
        assert shard_idx is not None, "shard_idx must be set when writing HF shards"

        from safetensors.torch import save_file

        state_dict = {}
        total_size = 0
        for name, tensor in named_tensors:
            if name in state_dict:
                raise ValueError(f"Duplicate HF tensor while saving: {name}")
            total_size += tensor.numel() * tensor.element_size()
            state_dict[name] = _tensor_for_safetensors(tensor)

        if not state_dict:
            return

        filename = self._next_filename(shard_idx)
        with self._lock:
            for name in state_dict:
                if name in self.weight_map:
                    raise ValueError(f"Duplicate HF tensor while saving: {name}")
            if filename in self.shard_files:
                raise ValueError(f"Duplicate HF shard file while saving: {filename}")
        if (self.path / filename).exists():
            raise ValueError(f"Duplicate HF shard file while saving: {filename}")

        save_file(state_dict, self.path / filename, metadata={"format": "pt"})
        with self._lock:
            for name in state_dict:
                if name in self.weight_map:
                    raise ValueError(f"Duplicate HF tensor while saving: {name}")
            self.shard_files.append(filename)
            self.total_size += total_size
            for name in state_dict:
                self.weight_map[name] = filename

    def state(self) -> dict[str, Any]:
        if not self.enabled:
            return {"total_size": 0, "weight_map": {}, "shard_files": []}
        with self._lock:
            return {
                "total_size": self.total_size,
                "weight_map": dict(self.weight_map),
                "shard_files": list(self.shard_files),
            }

    def finalize(self) -> None:
        if not self.enabled:
            return
        if not self.shard_files:
            raise ValueError("No HF tensors were produced while saving")

        total_files = len(self.shard_files)
        rename_map = {}
        for idx, old_name in enumerate(self.shard_files, start=1):
            new_name = f"model-{idx:05d}-of-{total_files:05d}.safetensors"
            os.replace(self.path / old_name, self.path / new_name)
            rename_map[old_name] = new_name

        final_weight_map = {name: rename_map[filename] for name, filename in self.weight_map.items()}
        index_data = {"metadata": {"total_size": self.total_size}, "weight_map": final_weight_map}
        with open(self.path / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2)

    def _next_filename(self, shard_idx: int) -> str:
        assert shard_idx is not None, "shard_idx must be set when naming HF shards"
        return f"model-{shard_idx + 1:05d}.safetensors"


def _write_pending_chunk(
    writer: _SafetensorShardWriter, pending_write: tuple[int, Any] | None
) -> tuple[int, Any] | None:
    if pending_write is not None:
        shard_idx, named_tensors = pending_write
        writer.write(named_tensors, shard_idx=shard_idx)
        selected_accelerator = accelerator.initialize_accelerator()
        if selected_accelerator is not None:
            selected_accelerator.ipc_collect()
            selected_accelerator.empty_cache()

    return None


def _create_hf_weight_iterator(
    *,
    args,
    model,
    model_name: str,
    quantization_config: dict[str, Any] | None,
) -> tuple[dict[str, torch.Tensor], Any]:
    from .update_weight.common import named_params_and_buffers
    from .update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

    hf_weight_iterator = HfWeightIteratorDirect(
        args=args,
        model=model,
        model_name=model_name,
        quantization_config=quantization_config,
        transform_ue8m0=False,
    )
    return dict(named_params_and_buffers(args, model)), hf_weight_iterator


def _finalize_distributed_shards(path: Path, local_state: dict[str, Any]) -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, local_state)
    else:
        states = [local_state]

    _finalize_local_shards(path, local_state, states, write_index=_is_global_rank_zero())

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _finalize_local_shards(
    path: Path,
    local_state: dict[str, Any],
    shard_states: list[dict[str, Any] | None],
    *,
    write_index: bool,
) -> None:
    """Rename this rank's shard files per the global plan; optionally write the index.

    The plan is deterministic from the gathered states, so each rank renames only
    its own files: on a non-POSIX shared filesystem another rank's unpublished
    writes are not visible, let alone renamable.
    """
    rename_map, index_data = _plan_shard_finalization(shard_states)
    for old_name in local_state.get("shard_files", []):
        os.replace(path / old_name, path / rename_map[old_name])
    if write_index:
        with open(path / "model.safetensors.index.json", "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2)


def _plan_shard_finalization(
    shard_states: list[dict[str, Any] | None],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Compute the shard rename map and index from every rank's gathered state."""
    shard_files = []
    total_size = 0
    raw_weight_map = {}

    for state in shard_states:
        if not state:
            continue
        if state.get("error"):
            raise RuntimeError(f"HF checkpoint save failed on a participating rank: {state['error']}")

        total_size += state.get("total_size", 0)
        for filename in state.get("shard_files", []):
            if filename in shard_files:
                raise ValueError(f"Duplicate HF shard file while finalizing: {filename}")
            shard_files.append(filename)

        for name, filename in state.get("weight_map", {}).items():
            if name in raw_weight_map:
                raise ValueError(f"Duplicate HF tensor while finalizing: {name}")
            raw_weight_map[name] = filename

    if not shard_files:
        raise ValueError("No HF tensors were produced while saving")

    shard_files = sorted(shard_files, key=_shard_filename_sort_key)
    total_files = len(shard_files)
    rename_map = {}
    for idx, old_name in enumerate(shard_files, start=1):
        rename_map[old_name] = f"model-{idx:05d}-of-{total_files:05d}.safetensors"

    final_weight_map = {}
    for name, filename in raw_weight_map.items():
        if filename not in rename_map:
            raise ValueError(f"HF tensor {name} points to missing shard file {filename}")
        final_weight_map[name] = rename_map[filename]

    index_data = {"metadata": {"total_size": total_size}, "weight_map": final_weight_map}
    return rename_map, index_data


def _shard_filename_sort_key(filename: str) -> tuple[float, str]:
    prefix = "model-"
    suffix = ".safetensors"
    if filename.startswith(prefix) and filename.endswith(suffix):
        middle = filename[len(prefix) : -len(suffix)]
        if middle.isdigit():
            return int(middle), filename
    return math.inf, filename


def _tensor_for_safetensors(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    return tensor


def _clear_existing_hf_weights(path: Path) -> None:
    for item in path.iterdir():
        if item.is_file() and _is_hf_weight_file(item):
            item.unlink()


def _copy_hf_assets(origin_hf_dir: str, output_dir: Path) -> None:
    origin = Path(origin_hf_dir)
    if not origin.is_dir():
        raise ValueError(f"--hf-checkpoint must be a local directory when using raw --save-hf: {origin_hf_dir}")

    for item in origin.iterdir():
        if item.is_file():
            if _is_hf_weight_file(item):
                continue
            shutil.copy2(item, output_dir / item.name)


def _is_hf_weight_file(path: Path) -> bool:
    name = path.name
    return name in _HF_WEIGHT_FILE_NAMES or name.endswith(_HF_WEIGHT_FILE_SUFFIXES)


def _is_global_rank_zero() -> bool:
    import torch.distributed as dist

    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _get_node_save_layout(args) -> tuple[int, int, bool, list[int]]:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return 1, 0, True, [0]

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gpus_per_node = int(getattr(args, "actor_num_gpus_per_node", None) or getattr(args, "num_gpus_per_node", 1) or 1)
    gpus_per_node = max(1, gpus_per_node)
    inferred_nodes = max(1, math.ceil(world_size / gpus_per_node))
    configured_nodes = int(getattr(args, "actor_num_nodes", None) or inferred_nodes)
    num_nodes = max(1, min(configured_nodes, inferred_nodes))
    writer_ranks = [node * gpus_per_node for node in range(num_nodes) if node * gpus_per_node < world_size]
    node_rank = min(rank // gpus_per_node, num_nodes - 1)
    return len(writer_ranks), node_rank, rank in writer_ranks, writer_ranks


def _raise_if_rank_zero_failed(context: str, error: str | None) -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        payload = [error]
        dist.broadcast_object_list(payload, src=0)
        error = payload[0]

    if error is not None:
        raise RuntimeError(f"Failed to {context}: {error}")
