"""Qwen4-35B-A3B plugin: 4-stream gated residual + GDN/QSA/PLE wiring.

Text-only implementation: 40 layers (30 GDN + 10 QSA), 256-expert top-8 MoE
with a shared expert, 4-stream hyper-connections, and a CPU-resident PLE
n-gram table. Long-context QSA switches to the sparse indexer path when a
sequence exceeds its 2048-token budget.
"""

import copy
import math
import os

import torch
import torch.distributed as dist
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.ssm.gated_delta_net.common import GatedDeltaNetSubmodules
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, get_transformer_layer_offset

from slime.utils.model_config import load_hf_config

from .ops import Qwen4GatedResidual
from .ple import Qwen4PLELayer, get_current_input_ids, set_current_input_ids

_INPUT_IDS_CAPTURE_INSTALLED = False


def _install_input_ids_capture():
    """Stash GPTModel.forward's input_ids for the PLE layer.

    Megatron only forwards input_ids to decoder layers for hash-routed MoE.
    Qwen4's PLE needs the original token ids at layer 2, so capture them at
    the model boundary; this is plugin-level and does not change Megatron.
    """
    global _INPUT_IDS_CAPTURE_INSTALLED
    if _INPUT_IDS_CAPTURE_INSTALLED:
        return
    from megatron.core.models.gpt import GPTModel

    original_forward = GPTModel.forward

    def forward(self, input_ids, *args, **kwargs):
        set_current_input_ids(input_ids)
        # Pipeline 1F1B with multiple micro-batches overwrites the global capture;
        # attach ids to this micro-batch's PackedSeqParams object, which mcore's
        # activation-recompute closure keeps for the backward recompute.
        packed = kwargs.get("packed_seq_params")
        if packed is None:
            for a in args:
                if hasattr(a, "cu_seqlens_q"):
                    packed = a
                    break
        if packed is not None and input_ids is not None:
            try:
                packed._qwen4_input_ids = input_ids
            except Exception:
                pass
        return original_forward(self, input_ids, *args, **kwargs)

    GPTModel.forward = forward
    _INPUT_IDS_CAPTURE_INSTALLED = True


def _create_varlen_compression_mask(inputs_embeds, cu_seqlens_q, group_size):
    """Cumulative valid-token counts for packed QSA compression (HF parity)."""
    cu = cu_seqlens_q.to(device=inputs_embeds.device, dtype=torch.long)
    lengths = cu.diff()
    offsets = torch.nn.functional.pad((lengths // group_size + 1).cumsum(0), (1, 0)) * group_size - cu
    total = inputs_embeds.shape[1]
    positions = torch.arange(total, device=inputs_embeds.device)
    sequence_ids = torch.searchsorted(cu[1:], positions, right=True)
    counts = positions + offsets[sequence_ids] + 1
    capacity = (cu.numel() - 2) * group_size
    return torch.cat((torch.arange(-capacity, 1, device=inputs_embeds.device), counts))


def _build_selection_mask(topk_indices, kv_length):
    """Boolean [.., kv_length] mask from QSA top-k indices (-1 = invalid)."""
    valid = topk_indices.ge(0) & topk_indices.lt(kv_length)
    safe = topk_indices.clamp(0, kv_length - 1)
    counts = torch.zeros(*topk_indices.shape[:-1], kv_length, dtype=torch.int32, device=topk_indices.device)
    if kv_length > 0:
        counts.scatter_add_(-1, safe.long(), valid.int())
    return counts.ne(0)


_CP_META_CACHE = {}


def _cp_zigzag_meta(doc_lens, cp_size, cp_rank, device):
    """Map this rank's zigzag CP rows back to (doc_id, position-in-doc)."""
    key = ("local", tuple(doc_lens), cp_size, cp_rank, str(device))
    cached = _CP_META_CACHE.get(key)
    if cached is not None:
        return cached
    doc_ids, positions = [], []
    for doc_id, length in enumerate(doc_lens):
        local = length // cp_size
        first = (local + 1) // 2
        second = local // 2
        j = torch.arange(local, dtype=torch.long)
        pos = torch.where(
            j < first,
            cp_rank * first + j,
            length - (cp_rank + 1) * second + (j - first),
        )
        doc_ids.append(torch.full((local,), doc_id, dtype=torch.long))
        positions.append(pos)
    meta = (torch.cat(doc_ids).to(device), torch.cat(positions).to(device))
    _CP_META_CACHE[key] = meta
    return meta


def _cp_full_meta(doc_lens, device):
    """Doc id and natural position for every token of the packed sequence."""
    key = ("full", tuple(doc_lens), str(device))
    cached = _CP_META_CACHE.get(key)
    if cached is not None:
        return cached
    doc_ids, positions = [], []
    for doc_id, length in enumerate(doc_lens):
        doc_ids.append(torch.full((length,), doc_id, dtype=torch.long))
        positions.append(torch.arange(length, dtype=torch.long))
    meta = (torch.cat(doc_ids).to(device), torch.cat(positions).to(device))
    _CP_META_CACHE[key] = meta
    return meta


def _cp_gather_index(doc_lens, cp_size, device):
    """Scatter index for rank-major gathered shards into natural token order."""
    key = ("gather", tuple(doc_lens), cp_size, str(device))
    cached = _CP_META_CACHE.get(key)
    if cached is not None:
        return cached
    offsets = []
    offset = 0
    for length in doc_lens:
        offsets.append(offset)
        offset += length
    order = []
    # Gathered layout is rank-major (concat of each rank's local stream, which
    # itself concatenates all documents in order): outer rank, inner doc.
    for cp_rank in range(cp_size):
        for length, offset in zip(doc_lens, offsets, strict=True):
            local = length // cp_size
            first = (local + 1) // 2
            second = local // 2
            j = torch.arange(local, dtype=torch.long)
            pos = torch.where(
                j < first,
                cp_rank * first + j,
                length - (cp_rank + 1) * second + (j - first),
            )
            order.append(offset + pos)
    index = torch.cat(order).to(device)
    _CP_META_CACHE[key] = index
    return index


def _cp_all_gather_rows(tensor, cp_group):
    """All-gather sequence-sharded rows; returns rank-major [cp*T_local, ...].

    Uses the autograd-aware functional collective so training gradients flow
    back to the owning rank via reduce-scatter.
    """
    import torch.distributed.nn.functional as dist_nn

    parts = dist_nn.all_gather(tensor.contiguous(), group=cp_group)
    return torch.cat(list(parts), dim=0)


class _GatherRows(torch.autograd.Function):
    """Row gather that keeps only int32 indices (and not the source values) for backward.

    ``ids32``/``valid`` may live on the host: only transient slices are moved to
    the GPU per block, so the big selected-index table (2+ GiB) does not occupy
    GPU memory.  The gather backward needs only the source shape, not its values.
    """

    @staticmethod
    def forward(ctx, x, ids32, valid):
        ids = ids32.to(x.device)
        ctx.x_shape = x.shape
        ctx.ids_shape = ids.shape
        ctx.save_for_backward(ids32, valid)
        return x[ids.long()]

    @staticmethod
    def backward(ctx, grad):
        ids32, valid = ctx.saved_tensors
        ids = ids32.to(grad.device)
        rows, k = ctx.ids_shape
        tail = ctx.x_shape[1:]
        g = grad.reshape(rows, k, *tail)
        if valid is not None:
            v = valid.to(grad.device)
            g = g * v.view(rows, k, *([1] * len(tail))).to(g.dtype)
        gx = torch.zeros(ctx.x_shape, dtype=grad.dtype, device=grad.device)
        gx.index_add_(0, ids.long().reshape(-1), g.reshape(-1, *tail))
        return gx, None, None


def _gather_rows(x, ids32, valid):
    return _GatherRows.apply(x, ids32, valid)


class _GatedResidualAdd(torch.autograd.Function):
    """out = residual + branch[..., None, :] * inject[..., :, None] per stream.

    Computed with a single in-place write into a fresh output (non-view) tensor;
    backward returns the residual gradient as-is and only needs branch/inject.
    """

    @staticmethod
    def forward(ctx, residual, branch, inject, streams, hidden):
        out = torch.empty_like(residual)
        torch.addcmul(
            residual.unflatten(-1, (streams, hidden)),
            branch.unsqueeze(-2),
            inject.unsqueeze(-1),
            out=out.unflatten(-1, (streams, hidden)),
        )
        ctx.save_for_backward(branch, inject)
        ctx.streams = streams
        ctx.hidden = hidden
        return out

    @staticmethod
    def backward(ctx, grad):
        branch, inject = ctx.saved_tensors
        streams, hidden = ctx.streams, ctx.hidden
        gv = grad.unflatten(-1, (streams, hidden))
        g_branch = (gv * inject.unsqueeze(-1)).sum(dim=-2)
        g_inject = (gv * branch.unsqueeze(-2)).sum(dim=-1)
        return grad, g_branch, g_inject, None, None


def _debug_mem(tag):
    if not os.getenv("QSA_DEBUG_MEM"):
        return
    try:
        rk = dist.get_rank()
    except Exception:
        rk = 0
    if rk == int(os.getenv("QSA_DEBUG_MEM")):
        print(
            f"{tag} alloc={torch.cuda.memory_allocated()/2**30:.2f} "
            f"reserved={torch.cuda.memory_reserved()/2**30:.2f} "
            f"max={torch.cuda.max_memory_allocated()/2**30:.2f}",
            flush=True,
        )


class Qwen4GDN(GatedDeltaNet):
    """mcore CP-capable GDN with Qwen4's sigmoid output gate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Qwen4's GDN gated norm applies the checkpoint weight directly; the
        # global --apply-layernorm-1p (zero-centered gamma) applies to the
        # other RMSNorms, not this one.
        if hasattr(self.out_norm, "zero_centered_gamma"):
            self.out_norm.zero_centered_gamma = False
        if os.getenv("QSA_DEBUG_GDN"):
            print(
                "GDN_CFG",
                "layer",
                self.layer_number,
                "zc",
                self.config.layernorm_zero_centered_gamma,
                "act",
                getattr(self.config.activation_func, "__name__", None),
                "fuse_norm",
                self.config.gdn_gated_output_norm_fusion,
                "backend",
                self.config.gdn_kernel_backend,
                "cp_mode",
                self.config.linear_cp_mode,
                "sp",
                self.config.sequence_parallel,
                "fp8",
                self.config.fp8,
                "out_norm_zc",
                getattr(self.out_norm, "zero_centered_gamma", None),
                "wsum",
                float(self.in_proj.weight.float().sum()),
                "normsum",
                float(self.out_norm.weight.float().sum()),
                flush=True,
            )

    def _apply_gated_norm_unfused(self, x, gate):
        x_dtype = x.dtype
        y = self.out_norm(x.reshape(-1, x.shape[-1]))
        y = y * torch.sigmoid(gate.reshape(-1, gate.shape[-1]).float())
        return y.to(x_dtype)


def _gdn_attention_spec(config) -> ModuleSpec:
    backend = TESpecProvider()
    return ModuleSpec(
        module=Qwen4GDN,
        submodules=GatedDeltaNetSubmodules(
            in_proj=backend.column_parallel_linear(),
            out_norm=backend.layer_norm(rms_norm=True, for_qk=False),
            out_proj=backend.row_parallel_linear(),
        ),
        metainfo={"fuse_input_layernorm": False},
    )


class Qwen4QSACoreAttention(torch.nn.Module):
    """SDPA core attention that consumes Qwen4's QSA selection mask.

    TE's THD path only accepts padding masks, so QSA layers use this eager
    per-sequence SDPA core attention instead. Short sequences take the causal
    fast path; long sequences pass the indexer's boolean mask.
    """

    def __init__(self, config=None, **kwargs):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_query_groups
        self.head_dim = config.kv_channels or (config.hidden_size // self.num_heads)
        self.qsa_indices = None
        # Context-parallel gather state, set by Qwen4QSASelfAttention for one call.
        self.cp_group = None
        self.cp_docs = None
        self.cp_local_meta = None

    def _cp_gather(self, rows):
        """Rebuild the full natural-order sequence from zigzag CP shards."""
        gathered = _cp_all_gather_rows(rows, self.cp_group)
        index = _cp_gather_index(tuple(self.cp_docs), self.cp_group.size(), rows.device)
        base = torch.zeros((sum(self.cp_docs),) + rows.shape[1:], dtype=rows.dtype, device=rows.device)
        return base.index_copy(0, index, gathered)

    def _forward_qsa_cp(self, query, key, value, scale):
        """Local queries attend to the gathered global keys/values."""
        assert query.shape[1] == 1, "QSA CP expects batch 1"
        if os.getenv("QSA_DEBUG_MEM"):
            try:
                rk = dist.get_rank()
            except Exception:
                rk = 0
            if rk == int(os.getenv("QSA_DEBUG_MEM")):
                print(
                    f"QSA_ATTN_MEM alloc={torch.cuda.memory_allocated()/2**30:.2f} "
                    f"max={torch.cuda.max_memory_allocated()/2**30:.2f}",
                    flush=True,
                )
        q = query[:, 0]
        k = self._cp_gather(key[:, 0])
        v = self._cp_gather(value[:, 0])
        if self.qsa_indices is not None:
            indices = self.qsa_indices
            outputs = []
            block = int(os.getenv("QSA_ATTN_BLOCK", "1024"))
            use_ckpt = torch.is_grad_enabled() and q.requires_grad

            def _attend_block(qb, ids, valid, k=k, v=v, scale=scale):
                kb = _gather_rows(k, ids, valid).transpose(1, 2)
                vb = _gather_rows(v, ids, valid).transpose(1, 2)
                mask = valid[:, None, None, :] if not bool(valid.all()) else None
                out = torch.nn.functional.scaled_dot_product_attention(
                    qb, kb, vb, attn_mask=mask, is_causal=False, enable_gqa=True, scale=scale
                )
                return out.squeeze(2).reshape(qb.shape[0], -1)

            for begin in range(0, q.shape[0], block):
                end = min(begin + block, q.shape[0])
                ids = indices[begin:end]
                valid = ids.ge(0)
                ids = ids.clamp_min(0)
                qb = q[begin:end].unsqueeze(2)
                if use_ckpt:
                    # Without this, every block's gathered K/V stays alive in
                    # the recompute graph (~270 MB x 4096 blocks at 1M).
                    outputs.append(
                        torch.utils.checkpoint.checkpoint(_attend_block, qb, ids, valid, use_reentrant=False)
                    )
                else:
                    outputs.append(_attend_block(qb, ids, valid))
            return torch.cat(outputs, dim=0).unsqueeze(1)
        doc_q, pos_q = self.cp_local_meta
        doc_k, pos_k = _cp_full_meta(tuple(self.cp_docs), q.device)
        mask = (doc_q[:, None] == doc_k[None, :]) & (pos_k[None, :] <= pos_q[:, None])
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            is_causal=False,
            enable_gqa=True,
            scale=scale,
        )
        return out.squeeze(0).transpose(0, 1).reshape(q.shape[0], -1).unsqueeze(1)

    def forward(
        self,
        query,
        key,
        value,
        attention_mask=None,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs,
    ):
        # THD passes [seq, heads, head_dim]; other paths may pass
        # [seq, batch, heads*head_dim].
        if query.dim() == 3:
            if query.shape[-1] == self.head_dim:
                query = query.unsqueeze(1)
                key = key.unsqueeze(1)
                value = value.unsqueeze(1)
            else:
                total, batch = query.shape[0], query.shape[1]
                query = query.view(total, batch, self.num_heads, self.head_dim)
                key = key.view(key.shape[0], key.shape[1], self.num_kv_heads, self.head_dim)
                value = value.view(value.shape[0], value.shape[1], self.num_kv_heads, self.head_dim)
        total, batch, num_heads, head_dim = query.shape
        num_kv_heads = key.shape[2]
        scale = 1.0 / math.sqrt(head_dim)

        if self.cp_group is not None and self.cp_group.size() > 1:
            return self._forward_qsa_cp(query, key, value, scale)

        if self.qsa_indices is not None:
            indices = self.qsa_indices
            q0 = query[:, 0]  # [T, H, D]
            k0 = key[:, 0]  # [T, KV, D]
            v0 = value[:, 0]
            outputs = []
            block = int(os.getenv("QSA_ATTN_BLOCK", "1024"))
            use_ckpt = torch.is_grad_enabled() and q0.requires_grad

            def _attend_block(qb, ids, valid, k0=k0, v0=v0, scale=scale):
                kb = k0[ids].transpose(1, 2)  # [rows, KV, K, D]
                vb = v0[ids].transpose(1, 2)
                mask = valid[:, None, None, :] if not bool(valid.all()) else None
                out = torch.nn.functional.scaled_dot_product_attention(
                    qb, kb, vb, attn_mask=mask, is_causal=False, enable_gqa=True, scale=scale
                )
                return out.squeeze(2).reshape(qb.shape[0], -1)

            for begin in range(0, total, block):
                end = min(begin + block, total)
                ids = indices[begin:end].to(device=k0.device, dtype=torch.long)
                valid = ids.ge(0)
                ids = ids.clamp_min(0)
                qb = q0[begin:end].unsqueeze(2)  # [rows, H, 1, D]
                if use_ckpt:
                    outputs.append(
                        torch.utils.checkpoint.checkpoint(_attend_block, qb, ids, valid, use_reentrant=False)
                    )
                else:
                    outputs.append(_attend_block(qb, ids, valid))
            return torch.cat(outputs, dim=0).unsqueeze(1)

        if packed_seq_params is not None and packed_seq_params.cu_seqlens_q is not None:
            cu = packed_seq_params.cu_seqlens_q.tolist()
            spans = list(zip(cu[:-1], cu[1:], strict=True))
            lengths = [end - start for start, end in spans]
        else:
            lengths = [total // batch] * batch
            spans = [(i * lengths[0], (i + 1) * lengths[0]) for i in range(batch)]

        outputs = []
        for index, (start, end) in enumerate(spans):
            length = lengths[index]
            for batch_index in range(batch):
                q = query[start:end, batch_index].transpose(0, 1).unsqueeze(0)  # [1, H, L, D]
                k = key[start:end, batch_index].transpose(0, 1).unsqueeze(0)
                v = value[start:end, batch_index].transpose(0, 1).unsqueeze(0)
                if num_kv_heads != num_heads:
                    repeat = num_heads // num_kv_heads
                    k = k.repeat_interleave(repeat, dim=1)
                    v = v.repeat_interleave(repeat, dim=1)
                if attention_mask is not None:
                    mask = attention_mask[index, :, :length, :length].unsqueeze(1)
                    out = torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, attn_mask=mask, is_causal=False, scale=scale
                    )
                else:
                    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
                outputs.append(out.squeeze(0).transpose(0, 1).reshape(length, -1))
        return torch.cat(outputs, dim=0).unsqueeze(1)


class Qwen4QSASelfAttention(SelfAttention):
    """SelfAttention with Qwen4's QSA indexer and sparse mask.

    For sequences within the 2048-token indexer budget the selected set equals
    the causal prefix, so dense attention is exact and no mask is built. Longer
    sequences build the indexer's top-k mask and hand it to core attention;
    this requires --attention-backend unfused.
    """

    def __init__(self, config, submodules, layer_number=None, **kwargs):
        super().__init__(config, submodules, layer_number=layer_number, **kwargs)
        hf_config = getattr(config, "qwen4_hf_config", None)
        self.indexer = None
        self.qsa_rotary = None
        self._qsa_long_indices = None
        if hf_config is not None:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import (
                Qwen4MoeTextQSAIndexer,
                Qwen4MoeTextRotaryEmbedding,
            )

            self.indexer = Qwen4MoeTextQSAIndexer(hf_config, max((layer_number or 1) - 1, 0))
            self.qsa_rotary = Qwen4MoeTextRotaryEmbedding(hf_config)

    def _build_qsa_mask(self, hidden_states, packed_seq_params):
        if self.indexer is None or os.getenv("QSA_DISABLE"):
            return None
        total = hidden_states.shape[0]
        if packed_seq_params is not None and packed_seq_params.cu_seqlens_q is not None:
            cu = packed_seq_params.cu_seqlens_q
            lengths = cu.diff().tolist()
        else:
            cu = None
            lengths = [total]
        # Only sequences longer than the indexer budget need the sparse mask;
        # shorter packed batches keep the causal fast path.
        if max(lengths) <= self.indexer.token_budget:
            return None
        self._qsa_long_indices = None
        chunk_threshold = int(os.getenv("QSA_CHUNK_THRESHOLD", "16384"))
        if max(lengths) > chunk_threshold:
            self._qsa_long_indices = self._chunked_qsa_indices_packed(hidden_states, lengths)
            return None
        hidden = hidden_states.transpose(0, 1)  # [1, total, hidden]
        if cu is not None:
            position_ids = torch.cat(
                [torch.arange(n, device=hidden.device, dtype=torch.long) for n in lengths]
            ).unsqueeze(0)
            cumulative_mask = _create_varlen_compression_mask(hidden, cu, self.indexer.compress_ratio)
        else:
            position_ids = torch.arange(total, device=hidden.device, dtype=torch.long).unsqueeze(0)
            cumulative_mask = torch.arange(0, total + 1, device=hidden.device).unsqueeze(0)
        if self.qsa_rotary.inv_freq.device != hidden.device:
            self.qsa_rotary = self.qsa_rotary.to(hidden.device)
        cos, sin = self.qsa_rotary(hidden, position_ids)
        topk = self.indexer(
            hidden_states=hidden,
            position_embeddings=(cos, sin),
            attention_mask=cumulative_mask,
        )
        selected = _build_selection_mask(topk, total)
        if cu is None:
            return selected.unsqueeze(1)
        max_len = max(lengths)
        mask = torch.zeros(len(lengths), 1, max_len, max_len, dtype=torch.bool, device=hidden.device)
        start = 0
        for index, length in enumerate(lengths):
            mask[index, 0, :length, :length] = selected[0, start : start + length, start : start + length]
            start += length
        return mask

    def _chunked_qsa_indices_packed(self, hidden_states, lengths):
        """Per-document chunked top-k indices for a packed sequence (non-CP).

        Returns a CPU int32 table of global packed token offsets, matching the
        local token order (documents concatenated)."""
        out = []
        offset = 0
        for n in lengths:
            n = int(n)
            if n <= 0:
                continue
            ids = self._chunked_qsa_indices(hidden_states[offset : offset + n], n)
            if offset:
                ids = torch.where(ids.ge(0), ids + offset, ids)
            out.append(ids)
            offset += n
        if not out:
            return torch.empty((0, 0), dtype=torch.int32)
        return torch.cat(out, dim=0)

    def _chunked_qsa_indices(self, hidden_states, total, block=4096):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        hidden = hidden_states.transpose(0, 1)  # [1, total, hidden]
        position_ids = torch.arange(total, device=hidden.device, dtype=torch.long).unsqueeze(0)
        if self.qsa_rotary.inv_freq.device != hidden.device:
            self.qsa_rotary = self.qsa_rotary.to(hidden.device)
        cos, sin = self.qsa_rotary(hidden, position_ids)
        indexer = self.indexer
        head_dim = indexer.index_head_dim
        ratio = indexer.compress_ratio
        qk = indexer.index_qk_proj(hidden)
        q, k = torch.split(qk, [indexer.index_n_heads * head_dim, head_dim], dim=-1)
        q = indexer.q_layernorm(q.reshape(1, total, -1, head_dim))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(1, total, 1, head_dim).squeeze(2)[0]
        groups = k[: (total // ratio) * ratio].reshape(-1, ratio, head_dim).float().mean(1).to(k.dtype)
        groups = indexer.k_layernorm(groups)
        cos_g = cos[0, ::ratio][: groups.shape[0]]
        sin_g = sin[0, ::ratio][: groups.shape[0]]
        groups = (
            apply_rotary_pos_emb(
                groups.unsqueeze(0).unsqueeze(2), cos=cos_g.unsqueeze(0), sin=sin_g.unsqueeze(0), unsqueeze_dim=2
            )
            .squeeze(0)
            .squeeze(1)
        )
        scale = 1.0 / math.sqrt(head_dim)
        budget_groups = indexer.token_budget // ratio
        out = []
        for start in range(0, total, block):
            end = min(start + block, total)
            qb = q[0, start:end].float()
            scores = torch.einsum("bhd,gd->bhg", qb, groups.float()).relu().sum(1) * scale
            rows = torch.arange(start, end, device=hidden.device)
            complete = (rows + 1) // ratio
            group_idx = torch.arange(groups.shape[0], device=hidden.device).unsqueeze(0)
            scores = scores.masked_fill(group_idx >= complete.unsqueeze(1), float("-inf"))
            max_k = int(torch.clamp(complete, max=budget_groups).max().item())
            if max_k == 0:
                ids = torch.full(
                    (end - start, indexer.token_budget + ratio - 1), -1, dtype=torch.int64, device=hidden.device
                )
            else:
                top = scores.topk(max_k, dim=-1).indices
                offsets = torch.arange(ratio, device=hidden.device)
                ids = (top.unsqueeze(-1) * ratio + offsets).reshape(end - start, -1)
                valid = (top < complete.unsqueeze(1)).unsqueeze(-1).expand(-1, -1, ratio)
                ids = torch.where(valid.reshape(end - start, -1), ids, -1)
            tail = complete.unsqueeze(1) * ratio + torch.arange(ratio - 1, device=hidden.device).unsqueeze(0)
            tail = torch.where(tail >= (rows + 1).unsqueeze(1), -1, tail)
            ids = torch.cat([ids, tail], dim=1)
            want = indexer.token_budget + ratio - 1
            if ids.shape[1] < want:
                ids = torch.nn.functional.pad(ids, (0, want - ids.shape[1]), value=-1)
            else:
                ids = ids[:, :want]
            out.append(ids.to(torch.int32))
        return torch.cat(out, dim=0).cpu()

    def _cp_qsa_local_indices(self, hidden_states, docs, meta, cp_group):
        """Top-k indexer selection for this rank's local queries (packed docs).

        Query/indexer projections run on the local zigzag shard.  Indexer keys
        are gathered across CP and reconstructed per document, compressed per
        document, and scored against the local queries of the same document at
        their true in-document positions.  Returned ids are global packed token
        offsets (``-1`` = invalid), so the attention gather can index the full
        packed key/value tensor directly.
        """
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        indexer = self.indexer
        ratio = indexer.compress_ratio
        head_dim = indexer.index_head_dim
        total_local = hidden_states.shape[0]
        hidden = hidden_states.transpose(0, 1)  # [1, T_local, hidden]
        _, pos = meta
        if self.qsa_rotary.inv_freq.device != hidden.device:
            self.qsa_rotary = self.qsa_rotary.to(hidden.device)
        cos, sin = self.qsa_rotary(hidden, pos.unsqueeze(0))
        qk = indexer.index_qk_proj(hidden)
        q, k = torch.split(
            qk,
            [
                indexer.index_n_heads * head_dim,
                indexer.index_kv_heads * head_dim,
            ],
            dim=-1,
        )
        q = indexer.q_layernorm(q.reshape(1, total_local, -1, head_dim))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(1, total_local, 1, head_dim).squeeze(2)[0]  # [T_local, dim]

        gathered = _cp_all_gather_rows(k, cp_group)
        scatter = _cp_gather_index(tuple(docs), cp_group.size(), k.device)
        total_global = int(sum(docs))
        base = torch.zeros((total_global, head_dim), dtype=k.dtype, device=k.device)
        k_full = base.index_copy(0, scatter, gathered)

        # Group RoPE positions reset per document; every doc shares the same
        # position -> cos/sin table, sliced per document below.
        max_doc = max(docs) if docs else 0
        if max_doc > 0:
            full_pos = torch.arange(max_doc, device=hidden.device, dtype=torch.long).unsqueeze(0)
            cos_full, sin_full = self.qsa_rotary(hidden[:, :1], full_pos)
            cos_g_all = cos_full[0, ::ratio]
            sin_g_all = sin_full[0, ::ratio]
        else:
            cos_g_all = sin_g_all = None

        scale = 1.0 / math.sqrt(head_dim)
        block = int(os.getenv("QSA_INDEX_BLOCK", "1024"))
        want = indexer.token_budget + ratio - 1
        q = q[0]  # [T_local, heads, dim]
        out = []
        doc_offset = 0
        local_offset = 0
        cp_size = cp_group.size()
        for doc_len in docs:
            doc_len = int(doc_len)
            local_len = doc_len // cp_size
            local_start = local_offset
            local_end = local_offset + local_len
            local_offset = local_end
            n_groups = doc_len // ratio
            budget_groups = min(n_groups, indexer.token_budget // ratio)
            if local_len == 0:
                doc_offset += doc_len
                continue
            if n_groups == 0:
                out.append(torch.full((local_len, want), -1, dtype=torch.int32, device=q.device))
                doc_offset += doc_len
                continue
            q_doc = q[local_start:local_end]
            pos_doc = pos[local_start:local_end]
            k_doc = k_full[doc_offset : doc_offset + n_groups * ratio]
            groups = k_doc.reshape(n_groups, ratio, head_dim).float().mean(1).to(k.dtype)
            groups = indexer.k_layernorm(groups)
            cos_g = cos_g_all[:n_groups]
            sin_g = sin_g_all[:n_groups]
            groups = (
                apply_rotary_pos_emb(
                    groups.unsqueeze(0).unsqueeze(2),
                    cos=cos_g.unsqueeze(0),
                    sin=sin_g.unsqueeze(0),
                    unsqueeze_dim=2,
                )
                .squeeze(0)
                .squeeze(1)
            )
            for start in range(0, local_len, block):
                end = min(start + block, local_len)
                qb = q_doc[start:end].float()
                scores = torch.einsum("bhd,gd->bhg", qb, groups.float()).relu().sum(1) * scale
                rows = pos_doc[start:end]
                complete = (rows + 1) // ratio
                group_idx = torch.arange(n_groups, device=hidden.device).unsqueeze(0)
                scores = scores.masked_fill(group_idx >= complete.unsqueeze(1), float("-inf"))
                max_k = int(torch.clamp(complete, max=budget_groups).max().item())
                if max_k == 0:
                    ids = torch.full((end - start, want), -1, dtype=torch.int64, device=hidden.device)
                else:
                    top = scores.topk(max_k, dim=-1).indices
                    offsets = torch.arange(ratio, device=hidden.device)
                    ids = (top.unsqueeze(-1) * ratio + offsets).reshape(end - start, -1)
                    valid = (top < complete.unsqueeze(1)).unsqueeze(-1).expand(-1, -1, ratio)
                    ids = torch.where(valid.reshape(end - start, -1), ids, -1)
                tail = complete.unsqueeze(1) * ratio + torch.arange(ratio - 1, device=hidden.device).unsqueeze(0)
                tail = torch.where(tail >= (rows + 1).unsqueeze(1), -1, tail)
                ids = torch.cat([ids, tail], dim=1)
                if ids.shape[1] < want:
                    ids = torch.nn.functional.pad(ids, (0, want - ids.shape[1]), value=-1)
                else:
                    ids = ids[:, :want]
                if doc_offset:
                    ids = torch.where(ids.ge(0), ids + doc_offset, ids)
                out.append(ids.to(torch.int32))
            doc_offset += doc_len
        assert (
            local_offset == total_local
        ), f"CP QSA meta rows {local_offset} != local tokens {total_local} (docs={docs})"
        if not out:
            return torch.empty((0, want), dtype=torch.int32, device=q.device)
        return torch.cat(out, dim=0)

    def _cp_qsa_plan(self, hidden_states, packed_seq_params, cp_group):
        docs = packed_seq_params.cu_seqlens_q.diff().tolist()
        meta = _cp_zigzag_meta(tuple(docs), cp_group.size(), cp_group.rank(), hidden_states.device)
        if self.indexer is None or os.getenv("QSA_DISABLE"):
            return None, meta
        if max(docs) <= self.indexer.token_budget:
            return None, meta
        return self._cp_qsa_local_indices(hidden_states, docs, meta, cp_group), meta

    def _apply_output_gate(self, x, gate):
        """bf16 sigmoid gate scale (matches HF; mcore's default keeps fp32 scale).

        At 1M tokens the fp32 scale is 4 GiB; computing the sigmoid directly in
        the parameter dtype avoids that transient and halves the saved scale.
        """
        gate = gate.contiguous().view(*x.shape)
        return (x * torch.sigmoid(gate)).to(x.dtype)

    def forward_pre_attn_and_core_attn(self, hidden_states, attention_mask, *args, **kwargs):
        packed_seq_params = kwargs.get("packed_seq_params")
        cp_group = getattr(self.pg_collection, "cp", None)
        if (
            cp_group is not None
            and cp_group.size() > 1
            and packed_seq_params is not None
            and packed_seq_params.cu_seqlens_q is not None
        ):
            assert self.config.cp_partition_mode == "zigzag", (
                "QSA CP currently expects the zigzag attention layout, got " f"{self.config.cp_partition_mode!r}"
            )
            _debug_mem("ATTN_PLAN_PRE")
            indices, meta = self._cp_qsa_plan(hidden_states, packed_seq_params, cp_group)
            _debug_mem("ATTN_PLAN_POST")
            core = self.core_attention
            core.cp_group = cp_group
            core.cp_docs = tuple(packed_seq_params.cu_seqlens_q.diff().tolist())
            core.cp_local_meta = meta
            core.qsa_indices = indices
            try:
                return super().forward_pre_attn_and_core_attn(hidden_states, None, *args, **kwargs)
            finally:
                core.cp_group = None
                core.cp_docs = None
                core.cp_local_meta = None
                core.qsa_indices = None
        qsa_mask = self._build_qsa_mask(hidden_states, packed_seq_params)
        if qsa_mask is not None:
            attention_mask = qsa_mask
        self.core_attention.qsa_indices = self._qsa_long_indices
        try:
            return super().forward_pre_attn_and_core_attn(hidden_states, attention_mask, *args, **kwargs)
        finally:
            self.core_attention.qsa_indices = None


def _dense_attention_spec(config) -> ModuleSpec:
    """TE SelfAttention without the fused input norm.

    Qwen4's hc_norm is the only layer-input normalization. The stock TE spec
    fuses an RMSNorm into linear_qkv; this builds the same attention with a
    plain column-parallel linear instead.
    """
    backend = TESpecProvider()
    qk_norm = backend.layer_norm(for_qk=True) if config.qk_layernorm else IdentityOp
    return ModuleSpec(
        module=Qwen4QSASelfAttention,
        params={"attn_mask_type": AttnMaskType.causal},
        submodules=SelfAttentionSubmodules(
            linear_qkv=backend.column_parallel_linear(),
            core_attention=ModuleSpec(module=Qwen4QSACoreAttention),
            linear_proj=backend.row_parallel_linear(),
            q_layernorm=qk_norm,
            k_layernorm=qk_norm,
        ),
    )


class Qwen4MoeLayer(TransformerLayer):
    """TransformerLayer with Qwen4's 4-stream gated residual.

    Qwen4 has no input/post-attention layernorm: hc_norm inside each branch
    produces the normalized layer input. The final mixer is registered on the
    last layer and collapses 4H -> H.
    """

    def __init__(self, *args, hf_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.hf_config = hf_config
        n = hf_config.hc_count
        hidden = self.config.hidden_size
        lowrank = hf_config.hc_lowrank
        eps = hf_config.rms_norm_eps
        self.attn_hyper_connection = Qwen4GatedResidual(hidden, n, lowrank, eps)
        self.mlp_hyper_connection = Qwen4GatedResidual(hidden, n, lowrank, eps)
        if self.layer_number == self.config.num_layers:
            self.hyper_connection_mixer = Qwen4GatedResidual(hidden, n, lowrank, eps, use_combine=False)

        self.ple = None
        ple_layer_ids = list(getattr(hf_config, "ple_layer_ids", None) or [])
        if self.layer_number in ple_layer_ids:
            self.ple = Qwen4PLELayer(
                hf_config,
                layer_idx=self.layer_number - 1,
                ple_layer_index=ple_layer_ids.index(self.layer_number),
            )

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata=None):
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        # The PLE n-gram table is a frozen 41 GiB CPU parameter. Writing it into
        # every distributed checkpoint is impractical; it is reloaded from the
        # initial HF checkpoint on resume (see _slime_reload_from_hf).
        for key in [k for k in sharded_state_dict if k.endswith("ngram_embedding.weight")]:
            del sharded_state_dict[key]
        return sharded_state_dict

    def _chunked_hc(self, module, x):
        chunk = int(os.getenv("QSA_HC_CHUNK", "0"))
        if not chunk or x.shape[0] <= chunk or x.shape[1] != 1:
            return module(x)
        # Under activation recompute the layer forward is replayed with grad;
        # checkpoint each chunk so its internals are not retained across all
        # chunks at once (25 GiB at 1M tokens, CP=4).
        use_ckpt = self.training and bool(self.config.recompute_granularity)
        outs = []
        for start in range(0, x.shape[0], chunk):
            piece = x[start : start + chunk]
            if use_ckpt:
                outs.append(torch.utils.checkpoint.checkpoint(module, piece, use_reentrant=False))
            else:
                outs.append(module(piece))
        if isinstance(outs[0], tuple):
            # Qwen4GatedResidual returns (mixed, hyper_input, inject); the
            # residual is just the original input, so reuse it instead of
            # concatenating a full copy (16 GiB at 1M tokens).
            mixed = torch.cat([out[0] for out in outs], dim=0)
            inject = torch.cat([out[2] for out in outs], dim=0)
            return mixed, x, inject
        return torch.cat(outs, dim=0)

    def _add_residual(self, residual, branch_out, inject):
        """Gated hyper-connection residual update.

        The in-place form reuses the residual stream and saves a full
        copy.  Under activation recompute the layer output is a view inside
        CheckpointFunction, so mutating it in place is forbidden; fall back
        to out-of-place there.
        """
        inplace = residual.shape[1] == 1 and not (self.training and self.config.recompute_granularity)
        if inplace:
            streams = residual.shape[-1] // self.hf_config.hidden_size
            residual.view(residual.shape[0], streams, -1).addcmul_(
                branch_out.reshape(residual.shape[0], 1, -1).to(residual.dtype),
                inject.reshape(residual.shape[0], streams, 1).to(residual.dtype),
            )
            return residual
        # Single-kernel out-of-place addcmul in a custom autograd Function:
        # allocates only the result (no 4 GiB branch product transient) and
        # returns a non-view tensor (the pipeline deallocator requires it).
        streams = residual.shape[-1] // self.hf_config.hidden_size
        hidden = self.hf_config.hidden_size
        b = branch_out.to(residual.dtype)
        inj = inject.to(residual.dtype)
        return _GatedResidualAdd.apply(residual, b, inj, streams, hidden)

    def _ple_forward_cp(self, hidden_states, ids, packed_seq_params, cp_group):
        """CP-aware PLE: exchange the 9/11-token halo each zigzag chunk needs.

        The n-gram embedding needs ``context_len`` preceding ids and the
        dilated conv needs ``(kernel-1)*dilation`` preceding gated rows, so
        each rank gathers the tail of the natural predecessor chunk from the
        rank that owns it.
        """
        ple = self.ple
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        docs = packed_seq_params.cu_seqlens_q.diff().tolist()
        conv_pad = (ple.conv1d.kernel_size[0] - 1) * ple.conv1d.dilation[0]
        context = ple.ple_embedding.context_len
        id_halo = conv_pad + context
        hidden = hidden_states.transpose(0, 1)  # [1, T_local, 4H]
        ids = ids.reshape(-1)

        import torch.distributed.nn.functional as dist_nn

        tail_ids, tail_hidden, spans, shorts = [], [], [], []
        offset = 0
        for doc_index, length in enumerate(docs):
            local = length // cp_size
            if local % 2:
                # Trailing pad fragment (not a CP-sliced sample); loss is masked.
                shorts.append((doc_index, offset, local, None))
                offset += local
                continue
            half = local // 2
            if half < id_halo:
                # Short sample (or even pad fragment): gather the whole doc and
                # run PLE once, then keep this rank's zigzag positions.
                shorts.append((doc_index, offset, local, half))
                offset += local
                continue
            for slot in range(2):
                start = offset + slot * half
                tail_ids.append(ids[start + half - id_halo : start + half])
                tail_hidden.append(hidden[0, start + half - conv_pad : start + half])
            spans.append((doc_index, len(spans), offset, half))
            offset += local
        if tail_ids:
            tail_ids = torch.stack(tail_ids)
            tail_hidden = torch.stack(tail_hidden)
            gathered_ids = [torch.empty_like(tail_ids) for _ in range(cp_size)]
            dist.all_gather(gathered_ids, tail_ids, group=cp_group)
            gathered_hidden = dist_nn.all_gather(tail_hidden.contiguous(), group=cp_group)
        else:
            gathered_ids = gathered_hidden = None

        outputs = [None] * len(docs)
        for doc_index, tail_pos, start, half in spans:
            pieces = []
            for slot in range(2):
                begin = start + slot * half
                end = begin + half
                chunk = cp_rank if slot == 0 else 2 * cp_size - 1 - cp_rank
                if chunk == 0:
                    seg_hidden = hidden[:, begin:end]
                    seg_ids = ids[begin:end]
                    drop = 0
                    hidden_prefix = 0
                else:
                    prev = chunk - 1
                    if prev < cp_size:
                        owner, owner_slot = prev, 0
                    else:
                        owner, owner_slot = 2 * cp_size - 1 - prev, 1
                    entry = tail_pos * 2 + owner_slot
                    seg_hidden = torch.cat([gathered_hidden[owner][entry].unsqueeze(0), hidden[:, begin:end]], dim=1)
                    seg_ids = torch.cat([gathered_ids[owner][entry], ids[begin:end]])
                    drop = context
                    hidden_prefix = conv_pad
                seg = ple.forward_segment(seg_hidden, seg_ids.unsqueeze(0), drop)
                pieces.append(seg[:, hidden_prefix:])
            outputs[doc_index] = torch.cat(pieces, dim=1)

        for doc_index, start, local, half in shorts:
            if half is None:
                outputs[doc_index] = ple.forward_segment(
                    hidden[:, start : start + local], ids[start : start + local].unsqueeze(0), 0
                )
                continue
            local_hidden = hidden[:, start : start + local]
            local_ids = ids[start : start + local]
            parts_hidden = dist_nn.all_gather(local_hidden.contiguous(), group=cp_group)
            parts_ids = [torch.empty_like(local_ids) for _ in range(cp_size)]
            dist.all_gather(parts_ids, local_ids, group=cp_group)
            chunks_hidden, chunks_ids = [], []
            for chunk in range(2 * cp_size):
                if chunk < cp_size:
                    owner, slot = chunk, 0
                else:
                    owner, slot = 2 * cp_size - 1 - chunk, 1
                beg = slot * half
                chunks_hidden.append(parts_hidden[owner][:, beg : beg + half])
                chunks_ids.append(parts_ids[owner][beg : beg + half])
            full_out = ple.forward_segment(
                torch.cat(chunks_hidden, dim=1), torch.cat(chunks_ids, dim=0).unsqueeze(0), 0
            )
            c0 = cp_rank
            c1 = 2 * cp_size - 1 - cp_rank
            outputs[doc_index] = torch.cat(
                [full_out[:, c0 * half : (c0 + 1) * half], full_out[:, c1 * half : (c1 + 1) * half]],
                dim=1,
            )
        return torch.cat(outputs, dim=1)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        inference_context=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        padding_mask=None,
        input_ids=None,
        **kwargs,
    ):
        if os.getenv("QSA_DEBUG_MEM"):
            try:
                rk = dist.get_rank()
            except Exception:
                rk = 0
            if rk == int(os.getenv("QSA_DEBUG_MEM")):
                print(
                    f"LAYER_MEM layer={self.layer_number} alloc={torch.cuda.memory_allocated()/2**30:.2f} "
                    f"reserved={torch.cuda.memory_reserved()/2**30:.2f} max={torch.cuda.max_memory_allocated()/2**30:.2f}",
                    flush=True,
                )
        n = self.hf_config.hc_count
        if self.layer_number == 1:
            hidden_states = (
                hidden_states.unsqueeze(-2)
                .expand(*hidden_states.shape[:-1], n, hidden_states.shape[-1])
                .flatten(-2)
                .contiguous()
            )

        if self.ple is not None:
            ids = input_ids
            if ids is None and packed_seq_params is not None:
                ids = getattr(packed_seq_params, "_qwen4_input_ids", None)
            if ids is None:
                ids = get_current_input_ids()
            if ids is None:
                raise RuntimeError("Qwen4 PLE layer requires input_ids, but none were captured")
            cp_group = getattr(self.pg_collection, "cp", None)
            if cp_group is not None and cp_group.size() > 1 and packed_seq_params is not None:
                ple_out = self._ple_forward_cp(hidden_states, ids, packed_seq_params, cp_group)
            else:
                cu_seqlens = packed_seq_params.cu_seqlens_q if packed_seq_params is not None else None
                ple_out = self.ple(hidden_states.transpose(0, 1), ids, cu_seqlens)
            hidden_states = hidden_states + ple_out.transpose(0, 1).to(hidden_states.dtype)

        # attention branch
        x, residual, inject = self._chunked_hc(self.attn_hyper_connection, hidden_states)
        _debug_mem(f"PRE_ATTN layer={self.layer_number}")
        attn_out, attn_bias = self.self_attention(
            x,
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
        )
        if attn_bias is not None:
            attn_out = attn_out + attn_bias
        hidden_states = self._add_residual(residual, attn_out, inject)

        # mlp branch
        x, residual, inject = self._chunked_hc(self.mlp_hyper_connection, hidden_states)
        moe_chunk = int(os.getenv("QSA_MOE_CHUNK", "0"))
        if moe_chunk and x.shape[0] > moe_chunk and x.shape[1] == 1:
            # Long-sequence MoE: dispatch a block of tokens at a time so the
            # top-k token replication buffer stays bounded. R3 replay is not
            # chunk-aware yet, so use this only for long-context forward.
            use_ckpt = self.training and bool(self.config.recompute_granularity)
            outs = []
            biases = []
            for start in range(0, x.shape[0], moe_chunk):
                end = min(start + moe_chunk, x.shape[0])
                chunk_x = x[start:end]
                chunk_mask = None
                if padding_mask is not None and torch.is_tensor(padding_mask):
                    chunk_mask = padding_mask[start:end]
                if use_ckpt:

                    def _run(inp, mask=chunk_mask):
                        o, b = self.mlp(inp, padding_mask=None)
                        return o if b is None else o + b

                    outs.append(torch.utils.checkpoint.checkpoint(_run, chunk_x, use_reentrant=False))
                else:
                    out, bias = self.mlp(chunk_x, padding_mask=chunk_mask)
                    outs.append(out)
                    if bias is not None:
                        biases.append(bias)
            mlp_out = torch.cat(outs, dim=0)
            mlp_bias = torch.cat(biases, dim=0) if biases else None
        else:
            mlp_out, mlp_bias = self.mlp(x, padding_mask=padding_mask)
        if mlp_bias is not None:
            mlp_out = mlp_out + mlp_bias
        hidden_states = self._add_residual(residual, mlp_out, inject)

        if self.layer_number == self.config.num_layers:
            hidden_states = self._chunked_hc(self.hyper_connection_mixer, hidden_states)

        return hidden_states, context


def get_qwen4_moe_spec(args, config, vp_stage):
    hf_config = load_hf_config(args.hf_checkpoint, trust_remote_code=True)
    text_config = getattr(hf_config, "text_config", hf_config)
    _install_input_ids_capture()

    if config.tensor_model_parallel_size != 1:
        raise ValueError("Qwen4 hyper-connections require TP=1; shard with EP/PP/CP instead")
    # Pipeline payloads carry 4 hidden streams between stages.
    config.variable_seq_lengths = True
    config.bias_activation_fusion = False
    # Qwen4's q_proj always emits query + output gate (2x heads); this is not
    # optional per checkpoint.
    config.attention_output_gate = True
    config.qwen4_hf_config = text_config
    config.linear_num_key_heads = text_config.linear_num_key_heads
    config.linear_num_value_heads = text_config.linear_num_value_heads
    config.linear_key_head_dim = text_config.linear_key_head_dim
    config.linear_value_head_dim = text_config.linear_value_head_dim
    config.linear_conv_kernel_dim = text_config.linear_conv_kernel_dim
    config.linear_attention_freq = [
        1 if layer_type == "linear_attention" else 0 for layer_type in text_config.layer_types
    ]
    config.gdn_kernel_backend = getattr(config, "gdn_kernel_backend", None) or "fla"
    if config.context_parallel_size > 1:
        config.linear_cp_mode = "chunkwise"

    spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True, vp_stage=vp_stage)
    # Qwen4 has no final norm: the learned mixer on the last layer normalizes.
    spec.layer_norm = IdentityOp

    # The block spec fuses the input norm into linear_qkv. Qwen4's hc_norm is
    # the only input norm, so use a non-fused TE attention spec instead.
    full_attention_spec = _dense_attention_spec(config)
    gdn_attention_spec = _gdn_attention_spec(config)
    offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
    layer_types = text_config.layer_types

    for index, layer in enumerate(spec.layer_specs):
        layer = copy.deepcopy(layer)
        layer.module = Qwen4MoeLayer
        layer.params = {**(layer.params or {}), "hf_config": text_config}
        # Qwen4's hc_norm replaces both layernorms.
        layer.submodules.input_layernorm = IdentityOp
        layer.submodules.pre_mlp_layernorm = IdentityOp
        if layer_types[index + offset] == "linear_attention":
            layer.submodules.self_attention = copy.deepcopy(gdn_attention_spec)
        else:
            # Dense QSA equivalent; no fused input norm.
            layer.submodules.self_attention = copy.deepcopy(full_attention_spec)
        spec.layer_specs[index] = layer
    return spec
