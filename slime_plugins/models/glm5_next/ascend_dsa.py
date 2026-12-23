"""Frozen training indexer using the same public NPU operators as SGLang.

Each packed document gets a temporary paged pool cache. Keys are already
projected and normalized, including the inference BF16 rounding boundary.
Only the final token indices are consumed by the differentiable attention.
"""

from itertools import pairwise

import torch
import torch.nn.functional as F

from .parity import packed_boundaries, replay_value, serving_value


@torch.no_grad()
def _pool_indices(q, k, weights, gates, ape, boundaries, topk, pool_size):
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or q.shape[-1] != 128:
        raise ValueError("SGLang KPool requires BF16 Q/K and head dimension 128")
    if pool_size <= 0 or topk <= 0 or topk % pool_size:
        raise ValueError("KPool topk must be positive and divisible by pool_size")
    width = ((topk + pool_size - 1 + 63) // 64) * 64
    output = torch.full((q.shape[0], 1, width), -1, dtype=torch.int32, device=q.device)
    slots_per_page = 128
    for start, end in pairwise(boundaries):
        if end == start:
            continue
        length = end - start
        positions = torch.arange(length, device=q.device, dtype=torch.int64)
        pools = length // pool_size
        if pools == 0:
            tail = torch.arange(pool_size - 1, device=q.device)
            output[start:end, 0, topk : topk + pool_size - 1] = torch.where(
                tail[None] <= positions[:, None], tail[None] + start, -1
            ).int()
            continue

        from sgl_kernel_npu.operators.indexer import (
            pack_pool_key_indexer_indices,
            pool_key_indexer,
            prepare_pool_key_indexer_inputs,
        )
        from sgl_kernel_npu.operators.mem_cache import kpool_assemble_softmax_rotate_write_cache

        # Page zero is reserved, matching inference's nonzero pool page table.
        pages = (pools + slots_per_page - 1) // slots_per_page
        cache = k.new_zeros((pages + 1, slots_per_page, 1, k.shape[-1]))
        tail_k = k.new_zeros((1, pool_size, k.shape[-1]))
        tail_score = gates.new_zeros(tail_k.shape)
        zeros = torch.zeros(pools, device=q.device, dtype=torch.int64)
        pool_ids = torch.arange(pools, device=q.device, dtype=torch.int64)
        kpool_assemble_softmax_rotate_write_cache(
            index_k_cache=cache,
            chunk_k=k[start:end].contiguous(),
            chunk_score=gates[start:end].contiguous(),
            tail_k=tail_k,
            tail_score=tail_score,
            req_pool_idx=zeros,
            n_from_tail=zeros.to(torch.int32),
            chunk_src_start=pool_ids * pool_size,
            tail_logical_base=zeros,
            ape=ape.float().contiguous(),
            loc=slots_per_page + pool_ids,
        )
        query_ends = torch.tensor([length], device=q.device, dtype=torch.int64)
        pool_lengths = torch.tensor([pools], device=q.device, dtype=torch.int64)
        pool_tails = torch.tensor([length % pool_size], device=q.device, dtype=torch.int64)
        table = torch.arange(1, pages + 1, device=q.device, dtype=torch.int32)[None]
        qs, ws, es, ls, ts, bs = prepare_pool_key_indexer_inputs(
            q[start:end].contiguous(),
            weights[start:end].contiguous(),
            query_ends,
            pool_lengths,
            pool_tails,
            table,
        )
        selected, _ = pool_key_indexer(
            query=qs,
            pool_key=cache,
            weights=ws.to(q.dtype),
            pool_tail_k=ts,
            actual_seq_q=es,
            actual_seq_k=ls,
            block_table=bs,
            layout_q="TND",
            layout_k="PA_BBND",
            topk=topk,
            pool_size=pool_size,
            mask_mode=3,
            quant_mode=-1,
            return_value=False,
        )
        selected = pack_pool_key_indexer_indices(
            indices=selected[:length],
            positions=positions,
            query_ends=query_ends,
            topk=topk,
            pool_size=pool_size,
        )
        output[start:end, 0, : selected.shape[-1]] = torch.where(selected >= 0, selected + start, -1).int()
    return output


def _index(indexer, x, q, bounds):
    from sglang.srt.hardware_backend.npu.glm5_next import project_head_weights, project_rows

    query = project_rows(q, indexer.wq_b.weight).view(-1, indexer.heads, indexer.dim)
    key = project_rows(x, indexer.wk.weight)
    norm = indexer.k_norm
    key = F.layer_norm(key.float(), (indexer.dim,), norm.weight.float(), norm.bias.float(), norm.eps).to(key.dtype)
    scores = project_rows(x, indexer.index_kpool_compress_gate)
    weights = project_head_weights(x, indexer.weights_proj.weight, indexer.heads)
    return _pool_indices(
        query, key, weights, scores, indexer.index_kpool_compress_ape, bounds, indexer.topk, indexer.pool_size
    )


@torch.no_grad()
def _paged_attention(q, kv, indices, scaling, boundaries, index_width):
    import torch_npu

    from .ascend_sparse import compact_sparse_indices

    pieces = []
    for begin, end in pairwise(boundaries):
        length = end - begin
        if length == 0:
            continue
        local_indices = indices[begin:end, ..., :index_width]
        local_indices = torch.where((local_indices >= begin) & (local_indices < end), local_indices - begin, -1)
        selected = compact_sparse_indices(local_indices, length)
        page_size = 64
        capacity = max(length, index_width + 1)
        pages = (capacity + page_size - 1) // page_size
        cache = F.pad(kv[begin:end], (0, 0, 0, 0, 0, pages * page_size - length))
        cache = cache.reshape(pages, page_size, 1, kv.shape[-1]).contiguous()
        query = q[begin:end].contiguous()
        q_rope = query.new_zeros((*query.shape[:-1], 64))
        k_rope = cache.new_zeros((*cache.shape[:-1], 64))
        lengths = torch.tensor([length], device=q.device, dtype=torch.int32)
        table = torch.arange(pages, device=q.device, dtype=torch.int32).view(1, -1)
        output, _, _ = torch_npu.npu_sparse_flash_attention(
            query=query,
            key=cache,
            value=cache,
            query_rope=q_rope,
            key_rope=k_rope,
            sparse_indices=selected,
            scale_value=float(scaling),
            actual_seq_lengths_query=lengths,
            actual_seq_lengths_kv=lengths,
            block_table=table,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
        pieces.append(output)
    return torch.cat(pieces, dim=0) if pieces else q.new_empty(q.shape)


def sparse_attention(layer, x, q_latent, q, kv, packed, cache):
    """Keep frozen routing and paged inference values separate from the differentiable attention."""
    from .ascend_sparse import sparse_attention as training_attention

    if q.dtype != torch.bfloat16 or kv.dtype != q.dtype or q.shape[-1] != 512:
        raise ValueError("GLM-5.3 Ascend sparse attention needs BF16 shared KV with 512 channels")
    bounds = packed_boundaries(packed, x.shape[0])
    indexer = layer.indexer
    signature = bounds, q.shape, q.device, q.dtype
    indices = replay_value(cache, "indices", signature, lambda: _index(indexer, x, q_latent, bounds))
    width = indexer.topk + indexer.pool_size - 1
    scale = layer.qk_dim**-0.5
    output = replay_value(
        cache, "attention", signature, lambda: _paged_attention(q, kv, indices, scale, bounds, width)
    )
    if torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad):
        return serving_value(training_attention(q, kv, indices, scale), output)
    return output
