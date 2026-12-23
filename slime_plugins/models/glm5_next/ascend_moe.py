"""Recompute GLM-5.3 expert contributions in the serving rank order."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .parity import replay_value, serving_value


def _stack(linear, count, dtype):
    # TE can expose a stacked parameter or one parameter per local expert.
    if hasattr(linear, "_get_weight_tensors"):
        parts = linear._get_weight_tensors()
    elif hasattr(linear, "weight"):
        weight = linear.weight
        parts = [weight] if isinstance(weight, torch.Tensor) else weight
    else:
        parts = [getattr(linear, f"weight{i}") for i in range(count)]
    weight = parts[0] if len(parts) == 1 and parts[0].ndim == 3 else torch.stack(list(parts))
    if weight.ndim != 3 or weight.shape[0] != count:
        raise ValueError("The grouped weights must follow the local expert order")
    return weight.to(dtype).contiguous()


def _routed(layer, x, weights, rank):
    from sglang.srt.hardware_backend.npu.glm5_next import clipped_swiglu
    from sglang.srt.hardware_backend.npu.moe.matmul import GroupedMatmul
    from sglang.srt.hardware_backend.npu.moe.routing import npu_moe_finalize_routing, npu_moe_init_routing

    count = layer.num_local_experts
    logits = F.linear(x, layer.router.weight.to(x.dtype)).float()
    probs, ids, _ = torch.ops.npu.npu_moe_gating_top_k(
        logits,
        k=layer.config.moe_router_topk,
        bias=layer.router.expert_bias.float(),
        k_group=1,
        group_count=1,
        group_select_mode=1,
        renorm=True,
        norm_type=1,
        routed_scaling_factor=1.0,
        eps=1e-20,
    )
    local = ids.int() - rank * count
    local = torch.where((local >= 0) & (local < count), local, -1)
    routes = npu_moe_init_routing(x, local, count, active_num=local.numel())
    matmul = GroupedMatmul()
    gate = matmul.forward(weights, "w13", routes.hidden_states, routes.expert_tokens, x.dtype, 1, False)
    hidden = clipped_swiglu(gate, layer.config.activation_func_clamp_value)
    hidden = matmul.forward(weights, "w2", hidden, routes.expert_tokens, x.dtype, 1, False)
    return npu_moe_finalize_routing(hidden, routes.expanded_row_idx, probs.to(x.dtype), local)


def _shared_weights(shared, rank, world, replicated):
    up, down = shared.linear_fc1.weight, shared.linear_fc2.weight
    if replicated:
        return (up, down) if rank == 0 else None
    gate, value = up.chunk(2, dim=0)
    local = torch.cat((gate.chunk(world)[rank], value.chunk(world)[rank]))
    return local, down.chunk(world, dim=1)[rank].contiguous()


def _serving_moe(layer, hidden):
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.npu.glm5_next import clipped_swiglu, reduce_rank_order

    group, count = layer.ep_group, layer.num_local_experts
    world, rank = group.size(), group.rank()
    config = layer.config
    if (
        world != 16
        or count != 18
        or hidden.dtype != torch.bfloat16
        or list(layer.local_expert_indices) != list(range(rank * count, (rank + 1) * count))
        or layer.shared_experts is None
        or getattr(config, "moe_mlp_glu_interleave_size", None)
        or config.moe_router_topk != 8
        or config.moe_router_score_function != "sigmoid"
        or layer.router.expert_bias is None
    ):
        raise ValueError("Expected GLM-5.3 BF16 sigmoid top-8, contiguous EP16 experts and separate gate/up weights")

    weights = SimpleNamespace(
        w13_weight=_stack(layer.experts.linear_fc1, count, hidden.dtype),
        w2_weight=_stack(layer.experts.linear_fc2, count, hidden.dtype),
    )
    shared = _shared_weights(layer.shared_experts, rank, world, envs.SGLANG_SHARED_EXPERT_TP1.get())
    local = hidden.reshape(-1, hidden.size(-1))
    result = torch.empty_like(local)
    # All ranks must participate in the same number of exchanges, even when
    # packed microbatches have different token counts. Bound the routing workspace.
    maximum = local.new_tensor(local.shape[0], dtype=torch.int64)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
    rows = int(maximum.item())
    for start in range(0, rows, 512):
        width = min(512, rows - start)
        part = local[start : start + width]
        x = local.new_empty((world * width, local.shape[-1]))
        dist.all_gather_into_tensor(x, F.pad(part, (0, 0, 0, width - len(part))).contiguous(), group=group)
        partial = _routed(layer, x, weights, rank) * config.moe_router_topk_scaling_factor
        if shared is not None:
            up, down = shared
            act = clipped_swiglu(F.linear(x, up), config.activation_func_clamp_value)
            partial = partial + F.linear(act, down)
        reduced = reduce_rank_order(partial, [width] * world, group)
        result[start : start + width] = reduced[: len(part)]
    return result.view_as(hidden)


def moe_forward(layer, hidden, padding_mask, cache):
    signature = (hidden.shape, hidden.device, hidden.dtype)
    output = replay_value(cache, "moe", signature, lambda: _serving_moe(layer, hidden))
    if torch.is_grad_enabled():
        native, bias = layer(hidden, padding_mask=padding_mask)
        if bias is not None:
            raise ValueError("GLM-5.3 expects bias-free experts")
        return serving_value(native, output)
    return output
