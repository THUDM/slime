import inspect
import re
from argparse import Namespace
from collections import deque
from collections.abc import Iterator, Sequence

import torch
import torch.distributed as dist
from megatron.core import mpu
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from slime.utils.types import ParamInfo


def _gather_param_partitions(data, tp_size, tp_group, *, async_op):
    if data.is_cuda and dist.get_backend(tp_group) == "nccl":
        # Keep a leading rank dimension for projections that need a layout change.
        partitions = data.new_empty((tp_size, *data.shape))
        handle = dist.all_gather_into_tensor(partitions, data.contiguous(), group=tp_group, async_op=async_op)
    else:
        partitions = [torch.empty_like(data) for _ in range(tp_size)]
        handle = dist.all_gather(partitions, data, group=tp_group, async_op=async_op)
    return partitions, handle


def _merge_param_partitions(name, partitions, partition_dim, partition_sections=None):
    if partition_sections is not None:
        tp_size = len(partitions)
        if any(size % tp_size for size in partition_sections):
            raise ValueError("Projection sections must be divisible by TP")
        local_sections = tuple(size // tp_size for size in partition_sections)
        split = [part.split(local_sections, dim=partition_dim) for part in partitions]
        result = torch.cat([part for section in zip(*split, strict=True) for part in section], dim=partition_dim)
        result.partition_sections = partition_sections
        return result
    if "linear_fc1.weight" in name or "linear_fc1.bias" in name:
        split = [part.chunk(2, dim=0) for part in partitions]
        partitions = [part[0] for part in split] + [part[1] for part in split]
    # Megatron grouped MoE exposes its FC2 partition dimension as zero.
    if "linear_fc2.weight" in name and partition_dim == 0:
        partition_dim = 1
    if isinstance(partitions, torch.Tensor):
        if partition_dim == 0:
            # NCCL already wrote ordinary column-parallel weights in their final order.
            return partitions.flatten(0, 1)
        partitions = partitions.unbind()
    return torch.cat(partitions, dim=partition_dim)


def all_gather_param(name: str, param: torch.nn.Parameter) -> torch.Tensor:
    """
    All-gather TP-sharded param to full tensor. expert_bias→param,
    non-TP/duplicated/TP-size-1→param.data.
    Uses expert-TP for ".experts.", else regular-TP. linear_fc1 rechunked (GLU), linear_fc2 dim fix.
    """
    if "expert_bias" in name:
        return param

    assert hasattr(param, "tensor_model_parallel"), f"{name} does not have tensor_model_parallel attribute"
    data = param.data
    if (sections := getattr(param, "partition_sections", None)) is not None:
        data.partition_sections = sections
    if not param.tensor_model_parallel or getattr(param, "parallel_mode", None) == "duplicated":
        return data

    if ".experts." in name:
        tp_size = mpu.get_expert_tensor_parallel_world_size()
    else:
        tp_size = mpu.get_tensor_model_parallel_world_size()

    if tp_size == 1:
        return data

    if ".experts." in name:
        tp_group = mpu.get_expert_tensor_parallel_group()
    else:
        tp_group = mpu.get_tensor_model_parallel_group()

    param_partitions, _ = _gather_param_partitions(data, tp_size, tp_group, async_op=False)
    partition_dim = param.partition_dim
    assert param.partition_stride == 1 or (
        param.partition_stride == 2 and "linear_fc1" in name
    ), "partition_stride != 1 is not supported"
    return _merge_param_partitions(name, param_partitions, partition_dim, getattr(param, "partition_sections", None))


def all_gather_params_async(
    param_infos_and_params: list[tuple[ParamInfo, torch.Tensor]],
) -> list[torch.Tensor]:
    """Launch the bucket's TP/ETP gathers, then merge in parameter order."""
    gather_tasks = deque()
    for info, param in param_infos_and_params:
        if "expert_bias" in info.name:
            gather_tasks.append((info, param, None, None))
        elif not param.tensor_model_parallel or getattr(param, "parallel_mode", None) == "duplicated":
            gather_tasks.append((info, param.data, None, None))
        else:
            is_expert = ".experts." in info.name
            tp_size = (
                mpu.get_expert_tensor_parallel_world_size()
                if is_expert
                else mpu.get_tensor_model_parallel_world_size()
            )
            if tp_size == 1:
                gather_tasks.append((info, param.data, None, None))
                continue

            tp_group = mpu.get_expert_tensor_parallel_group() if is_expert else mpu.get_tensor_model_parallel_group()
            parts, handle = _gather_param_partitions(param.data, tp_size, tp_group, async_op=True)
            gather_tasks.append((info, parts, handle, param.partition_dim))

    for _, _, handle, _ in gather_tasks:
        if handle is not None:
            handle.wait()

    # Drop each work handle and its temporary receive buffer as soon as its
    # projection is merged, rather than retaining two copies of the whole bucket.
    gathered_params = []
    while gather_tasks:
        info, parts, handle, partition_dim = gather_tasks.popleft()
        if handle is None:
            param = parts
        else:
            assert partition_dim is not None, "partition_stride != 1 is not supported"
            param = _merge_param_partitions(info.name, parts, partition_dim, info.attrs.get("partition_sections"))

        if (sections := info.attrs.get("partition_sections")) is not None:
            param.partition_sections = sections

        gathered_params.append(param)

    return gathered_params


def named_params_and_buffers(args: Namespace, model: Sequence[torch.nn.Module]) -> Iterator[tuple[str, torch.Tensor]]:
    """
    Yield (global_name, param/buffer) with consistent names across PP/EP. Adjusts indices for
    virtual PP + EP offsets. Handles decoder.layers, mtp.layers (Multi-Token Prediction), expert_bias.
    """
    ep_size = mpu.get_expert_model_parallel_world_size()
    ep_rank = mpu.get_expert_model_parallel_rank()
    if args.num_experts:
        expert_offset = ep_rank * args.num_experts // ep_size

    sig = inspect.signature(get_transformer_layer_offset)
    need_vp_stage = "vp_stage" in sig.parameters

    for vp_stage, model_module in enumerate(model):
        if need_vp_stage:
            layer_offset = get_transformer_layer_offset(model_module.config, vp_stage)
        else:
            layer_offset = get_transformer_layer_offset(model_module.config)
        for name, param in model_module.named_parameters():
            # for model without ddp wrap
            if not name.startswith("module.module."):
                name = "module." + name
            prefix = "module.module.language_model." if ".language_model." in name else "module.module."

            decoder_layers_pattern = r"module\.module\.(?:language_model\.)?decoder\.layers\.(\d+)\.(.+)"
            match = re.match(decoder_layers_pattern, name)
            if not match:
                # MTP (Multi-Token Prediction) layers for speculative decoding
                mtp_layers_pattern = r"module\.module\.(?:language_model\.)?mtp\.layers\.(\d+)\.(.+)"
                match = re.match(mtp_layers_pattern, name)
                if not match:
                    yield name, param
                    continue

                # MTP layer indices start from 0
                layer_idx, rest = match.groups()
                # GPT MTP: `transformer_layer.mlp.experts.*`. Hybrid (Nemotron-H) MTP nests a
                # HybridStack: `mtp_model_layer.layers.{k}.mlp.experts.*`. Both need the EP-local
                # expert index turned into the global one, or every EP rank publishes the same
                # names and the weight sync silently overwrites itself.
                expert_pattern = r"(.*?)mlp\.experts\.(.+)\.(weight|bias)(\d+)"
                match = re.fullmatch(expert_pattern, rest)
                if not match:
                    yield name, param
                    continue

                layer_path, rest, param_type, expert_idx = match.groups()
                expert_idx = int(expert_idx) + expert_offset
                yield f"{prefix}mtp.layers.{layer_idx}.{layer_path}mlp.experts.{rest}.{param_type}{expert_idx}", param
                continue

            layer_idx, rest = match.groups()
            layer_idx = int(layer_idx) + layer_offset

            # this is hardcoded for te grouped matmul
            expert_pattern = r"mlp\.experts\.(.+)\.(weight|bias)(\d+)"
            match = re.match(expert_pattern, rest)
            if match:
                rest, param_type, expert_idx = match.groups()
                expert_idx = int(expert_idx) + expert_offset
                yield f"{prefix}decoder.layers.{layer_idx}.mlp.experts.{rest}.{param_type}{expert_idx}", param
            else:
                yield f"{prefix}decoder.layers.{layer_idx}.{rest}", param

        # treat expert bias as normal parameters
        for name, buffer in model_module.named_buffers():
            # TODO shall we handle (almost) all buffers
            if "expert_bias" not in name:
                continue
            # for model without ddp wrap
            if not name.startswith("module.module."):
                name = "module." + name
            prefix = "module.module.language_model." if ".language_model." in name else "module.module."

            decoder_layers_pattern = r"module\.module\.(?:language_model\.)?decoder\.layers\.(\d+)\.(.+)"
            match = re.match(decoder_layers_pattern, name)
            if not match:
                yield name, buffer
            else:
                layer_idx, rest = match.groups()
                layer_idx = int(layer_idx) + layer_offset
                yield f"{prefix}decoder.layers.{layer_idx}.{rest}", buffer
