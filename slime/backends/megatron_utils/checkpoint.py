import inspect
import logging
import os
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint as _save_checkpoint_megatron
from megatron.training.global_vars import get_args

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed as dist
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = ["save_checkpoint"]


def _load_supports_restore_training_state():
    try:
        return "restore_training_state" in inspect.signature(_load_checkpoint_megatron).parameters
    except (TypeError, ValueError):
        return False


def _async_writer_class(async_strategy):
    if async_strategy == "nvrx":
        from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync
    else:
        from megatron.core.dist_checkpointing.strategies.filesystem_async import FileSystemWriterAsync
    return FileSystemWriterAsync


@contextmanager
def _stage_async_save_on_cpu(async_strategy="mcore"):
    FileSystemWriterAsync = _async_writer_class(async_strategy)

    get_save_function_and_args = FileSystemWriterAsync.get_save_function_and_args

    def get_cpu_save_function_and_args(writer):
        save_fn, preload_fn, save_args = get_save_function_and_args(writer)
        if preload_fn is not None:
            # TMS allocations cannot be sent through CUDA IPC. Stage them in the
            # trainer before the persistent worker receives the request; disk
            # writes and distributed finalization still run asynchronously.
            save_args[1] = preload_fn()
        return save_fn, None, save_args

    FileSystemWriterAsync.get_save_function_and_args = get_cpu_save_function_and_args
    try:
        yield
    finally:
        FileSystemWriterAsync.get_save_function_and_args = get_save_function_and_args


def save_checkpoint(iteration, model, optimizer, opt_param_scheduler, **kwargs):
    args = get_args()
    async_strategy = getattr(args, "async_strategy", "mcore")
    stage_on_cpu = args.async_save and args.offload_train
    with _stage_async_save_on_cpu(async_strategy) if stage_on_cpu else nullcontext():
        _save_checkpoint_megatron(iteration, model, optimizer, opt_param_scheduler, **kwargs)
    if getattr(args, "use_stateless_adam", False) and opt_param_scheduler is not None and dist.get_rank() == 0:
        # Megatron omits the scheduler together with --no-save-optim. Stateless
        # Adam needs no moments, but LR/WD progress must share the model's commit
        # boundary. Store this small payload inside the same checkpoint directory;
        # the joint checkpoint commit waits for and includes it in its manifest.
        path = Path(args.save) / f"iter_{iteration:07d}" / "opt_param_scheduler.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(opt_param_scheduler.state_dict(), temporary)
        temporary.replace(path)


def load_checkpoint(ddp_model, optimizer, opt_param_scheduler, checkpointing_context):
    # ref: how megatron `load_checkpoint` gets directory
    args = get_args()
    load_path = args.load

    assert Path(load_path).exists() and _is_dir_nonempty(
        load_path
    ), f"{args.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    if _is_megatron_checkpoint(load_path):
        if getattr(args, "use_stateless_adam", False):
            # The master parameters are rebuilt from the saved model. There are
            # no Adam moments to load, and Megatron must skip its optimizer keys.
            args.no_load_optim = True
        result = _load_checkpoint_megatron(
            ddp_model=ddp_model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            checkpointing_context=checkpointing_context,
            skip_load_to_model_and_opt=False,
            # Megatron ae76c60e6 only restores optimizer / scheduler / data progress on request.
            **({"restore_training_state": optimizer is not None} if _load_supports_restore_training_state() else {}),
        )
        _reload_hf_only_params(args, ddp_model)
        if getattr(args, "ckpt_step", None) is not None and not args.finetune and result[0] != args.ckpt_step:
            raise ValueError(
                f"Model loaded step {result[0]}, but checkpoint restoration requires step {args.ckpt_step}. "
                "The Megatron checkpoint loader must honor --ckpt-step (including zero)."
            )
        if getattr(args, "use_stateless_adam", False) and not args.finetune and opt_param_scheduler is not None:
            checkpoint = Path(load_path)
            if not re.fullmatch(r"iter_\d{7}", checkpoint.name):
                checkpoint /= f"iter_{result[0]:07d}"
            # Loading only the model without this file would silently restart
            # the learning-rate schedule. A missing payload is an invalid resume.
            opt_param_scheduler.load_state_dict(
                torch.load(checkpoint / "opt_param_scheduler.pt", map_location="cpu", weights_only=True)
            )
        return result
    else:
        return _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )


def _reload_hf_only_params(args, ddp_model):
    """Reload frozen parameters excluded from Megatron checkpoints from HF."""
    hf_path = getattr(args, "hf_checkpoint", None)
    if not hf_path:
        return
    from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights
    from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers

    names = {
        name
        for name, parameter in named_params_and_buffers(args, ddp_model)
        if getattr(parameter, "_slime_reload_from_hf", False)
    }
    if not names:
        return
    logger.info("Reloading %d HF-only parameter(s) from %s after Megatron checkpoint load", len(names), hf_path)
    load_hf_weights(args, ddp_model, hf_path, name_filter=names.__contains__)


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")
    from slime.backends.megatron_utils.hf_to_megatron import load_hf_weights

    load_hf_weights(args, ddp_model, load_path)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.fp16 or args.bf16) and optimizer is not None:
        assert not args.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)
