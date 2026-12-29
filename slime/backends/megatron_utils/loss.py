from argparse import Namespace
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import mpu
from torch.utils.checkpoint import checkpoint

from slime.data.tensor import TensorRef
from slime.utils.distributed_utils import distributed_masked_whiten
from slime.utils.misc import load_function
from slime.utils.ppo_utils import (
    _get_vocab_parallel_rank_size,
    calculate_linear_log_probs_and_entropy,
    calculate_log_probs_and_entropy,
    calculate_ragged_log_probs,
    calculate_topk_log_probs,
    compute_approx_kl,
    compute_cispo_loss,
    compute_gspo_kl,
    compute_opsm_mask,
    compute_policy_loss,
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_pg_loss_type,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
    importance_weights,
)
from slime.utils.score_centering import get_score_centering_is_config, score_centering_correction
from slime.utils.types import RolloutBatch

from .cp_utils import (
    all_gather_with_cp,
    get_logits_and_tokens_offset_with_cp,
    get_sum_of_sample_mean,
    slice_log_prob_with_cp,
)

ROLLOUT_TOP_P_TOKEN_KEYS = (
    "rollout_top_p_token_ids",
    "rollout_top_p_token_offsets",
)


# Optional capture of per-sample policy log-probs computed during the training
# forward. Used only when dumping train debug data in configs that skip the
# separate log-prob recompute (can_reuse_log_probs_in_loss / use_rollout_logprobs):
# the values are identical to a separate compute_log_prob pass, so we snapshot
# them here at no extra forward. Keyed by GLOBAL rollout position so the writer
# can put them back in sample order regardless of pipeline/microbatch order.
_LOG_PROB_CAPTURE: "dict[int, torch.Tensor] | None" = None


def enable_log_prob_capture() -> None:
    """Start capturing training-forward log-probs (call before ``train``)."""
    global _LOG_PROB_CAPTURE
    _LOG_PROB_CAPTURE = {}


def drain_captured_log_probs() -> "dict[int, torch.Tensor]":
    """Return captured ``{rollout_position: cp-local log_probs}`` and stop capturing."""
    global _LOG_PROB_CAPTURE
    captured = _LOG_PROB_CAPTURE or {}
    _LOG_PROB_CAPTURE = None
    return captured


def _maybe_capture_log_probs(batch: RolloutBatch, log_probs: list[torch.Tensor]) -> None:
    """Snapshot per-sample CP-local ``log_probs`` keyed by global rollout position.

    No-op unless :func:`enable_log_prob_capture` is active and the micro-batch
    carries ``partition`` (only added to the training keys when dumping). First
    occurrence per position wins, so multi-step training keeps the initial
    (old-policy) values. ``log_probs`` here is the per-sample list, in the same
    order as ``batch['partition']`` (both indexed by this micro-batch's
    ``micro_batch_indices``).
    """
    if _LOG_PROB_CAPTURE is None:
        return
    positions = batch.get("partition")
    if not positions:
        return
    for position, log_prob in zip(positions, log_probs, strict=True):
        if position not in _LOG_PROB_CAPTURE:
            _LOG_PROB_CAPTURE[position] = log_prob.detach().clone()


def get_rollout_top_p_logprob_kwargs(args: Namespace, batch: dict[str, Any]) -> dict[str, Any]:
    if args.rollout_top_p == 1.0:
        return {}

    top_p_token_ids = batch.get("rollout_top_p_token_ids")
    top_p_token_offsets = batch.get("rollout_top_p_token_offsets")
    if top_p_token_ids is None or top_p_token_offsets is None:
        raise ValueError("rollout_top_p != 1.0 requires rollout_top_p_token_ids and rollout_top_p_token_offsets.")
    return {
        "top_p_token_ids": top_p_token_ids,
        "top_p_token_offsets": top_p_token_offsets,
    }


def get_responses(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    apply_temperature: bool = True,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield response-aligned `(logits_chunk, tokens_chunk)` pairs per sample.

    After squeezing batch dimension and optionally applying temperature scaling, this
    function extracts the logits and tokens corresponding to response segments
    for each sample. When context parallelism is disabled, it slices directly
    from the concatenated sequence. With context parallelism enabled, it
    handles split sequences across ranks.

    Args:
        logits: Model outputs with shape `[1, T, V]` (policy) or `[1, T, 1]`
            (value). Must be float32.
        args: Configuration containing `rollout_temperature` for optional scaling.
        unconcat_tokens: List of token tensors (prompt+response) per sample.
        total_lengths: Total sequence lengths (prompt+response) per sample.
        response_lengths: Response segment lengths per sample.
        apply_temperature: Whether to divide outputs by `rollout_temperature`.

    Yields:
        Tuple of `(logits_chunk, tokens_chunk)` where `logits_chunk` is shape
        `[R, V]` (policy) or `[R, 1]` (value) and `tokens_chunk` is shape `[R]`
        (1D int64), both aligned to response tokens for one sample.
    """
    assert logits.dtype == torch.float32, f"{logits.dtype}"
    assert len(logits.shape) == 3, f"{logits.shape}"
    assert logits.size(0) == 1, f"{logits.shape}"
    logits = logits.squeeze(0)

    if apply_temperature and args.rollout_temperature != 1.0:
        logits = logits.div(args.rollout_temperature)

    cp_size = mpu.get_context_parallel_world_size()
    end = 0
    seq_start = 0
    for tokens, total_length, response_length in zip(unconcat_tokens, total_lengths, response_lengths, strict=False):
        if cp_size == 1:
            end += total_length
            start = end - response_length
            logits_chunk = logits[start - 1 : end - 1]
            tokens_chunk = tokens[-response_length:]
        elif args.allgather_cp:
            # DSA: global concat then contiguous CP split. Each rank owns logits for
            # global positions [chunk_start, chunk_end).
            logits_local_len = logits.size(0)
            cp_rank = mpu.get_context_parallel_rank()
            chunk_start = cp_rank * logits_local_len
            chunk_end = chunk_start + logits_local_len

            prompt_length = total_length - response_length
            resp_token_start = seq_start + prompt_length
            resp_token_end = seq_start + total_length
            logit_global_start = resp_token_start - 1
            logit_global_end = resp_token_end - 1

            s = max(logit_global_start, chunk_start)
            e = min(logit_global_end, chunk_end)
            if e <= s:
                logits_chunk = logits[0:0]
                tokens_chunk = tokens[0:0]
            else:
                logits_chunk = logits[s - chunk_start : e - chunk_start]
                tokens_chunk = tokens[(s + 1) - seq_start : (e + 1) - seq_start]
            assert logits_chunk.size(0) == tokens_chunk.size(0), f"{logits_chunk.size(0)} vs {tokens_chunk.size(0)}"
        else:
            chunk_size, chunks_offset, logits_offset, tokens_offset = get_logits_and_tokens_offset_with_cp(
                total_length, response_length
            )
            # Gather both spans together. Separate slices each allocate a full
            # [T, V] gradient in backward, even when one span is empty.
            response_rows = torch.cat(
                [
                    torch.arange(
                        end + i * chunk_size + start - chunk_start,
                        end + i * chunk_size + stop - chunk_start,
                        device=logits.device,
                    )
                    for i, ((chunk_start, _), (start, stop)) in enumerate(
                        zip(chunks_offset, logits_offset, strict=True)
                    )
                ]
            )
            # Empty index_select backward can launch a zero-sized CUDA grid
            # when the input requires 64-bit indexing. Keep its zero gradient
            # connected through a single empty slice instead.
            logits_chunk = logits.index_select(0, response_rows) if response_rows.numel() else logits[:0]
            end += 2 * chunk_size
            tokens_chunk = torch.cat([tokens[start:stop] for start, stop in tokens_offset])
            assert logits_chunk.size(0) == tokens_chunk.size(0), f"{logits_chunk.size(0)} vs {tokens_chunk.size(0)}"

        seq_start += total_length

        yield logits_chunk, tokens_chunk


def _allgather_cp_redistribute(
    res: dict[str, list[torch.Tensor]],
    *,
    logits_local_len: int,
    total_lengths: list[int],
    response_lengths: list[int],
) -> None:
    """Redistribute response tensors from allgather-CP layout to zigzag ring-attn layout.

    After allgather context parallelism, each rank holds a contiguous chunk of
    the global sequence.  This helper reconstructs per-sample full response
    tensors via a differentiable all-reduce and re-slices them into the zigzag
    CP pattern expected by downstream code.

    The *res* dict is modified **in-place**.

    Args:
        res: Dict mapping metric names to lists of per-sample tensors.
        logits_local_len: Local sequence length on this rank.
        total_lengths: Total sequence lengths (prompt + response) per sample.
        response_lengths: Response segment lengths per sample.
    """
    cp_group = mpu.get_context_parallel_group()
    cp_rank = mpu.get_context_parallel_rank()
    chunk_start = cp_rank * logits_local_len
    chunk_end = chunk_start + logits_local_len

    for key, values in res.items():
        # Skip keys where all values are None (e.g. entropy when not computed)
        if all(v is None for v in values):
            continue

        # Determine reference dtype/device from first non-None value
        ref_value = next(v for v in values if v is not None)
        ref_dtype = ref_value.dtype
        ref_device = ref_value.device

        # Reconstruct full response tensors with each rank's contiguous contribution
        full_resps = []
        seq_start = 0
        for value, total_length, response_length in zip(values, total_lengths, response_lengths, strict=False):
            prompt_length = total_length - response_length
            logit_global_start = seq_start + prompt_length - 1
            logit_global_end = seq_start + total_length - 1

            s = max(logit_global_start, chunk_start)
            e = min(logit_global_end, chunk_end)

            if value is None or e <= s:
                # This rank has no response logprobs for this sample
                full_resp = torch.zeros(
                    response_length,
                    dtype=ref_dtype,
                    device=ref_device,
                    requires_grad=ref_value.requires_grad,
                )
            else:
                resp_start = s - logit_global_start
                resp_end = e - logit_global_start
                full_resp = F.pad(value, (resp_start, response_length - resp_end))

            assert full_resp.size(0) == response_length, f"Expected {response_length}, got {full_resp.size(0)}"
            full_resps.append(full_resp)
            seq_start += total_length

        # Single differentiable all-reduce to gather full response from all CP ranks.
        all_cat = torch.cat(full_resps, dim=0)
        all_cat = dist.nn.all_reduce(all_cat, group=cp_group)

        # Re-slice each sample into zigzag CP pattern
        new_values = []
        for full_resp, total_length, response_length in zip(
            all_cat.split(response_lengths, dim=0), total_lengths, response_lengths, strict=False
        ):
            new_values.append(slice_log_prob_with_cp(full_resp, total_length, response_length))

        res[key] = new_values


def _build_shifted_tokens(
    T: int,
    device: torch.device,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    allgather_cp: bool,
) -> torch.Tensor:
    """Build shifted target tokens for the full packed/padded logits."""
    cp_size = mpu.get_context_parallel_world_size()

    # --- zigzag CP: completely different layout ---
    if cp_size > 1 and not allgather_cp:
        full_tokens = torch.zeros(T, dtype=torch.long, device=device)
        end = 0
        for tokens, total_length, response_length in zip(
            unconcat_tokens, total_lengths, response_lengths, strict=False
        ):
            chunk_size_cp, chunks_offset, logits_offset, tokens_offset = get_logits_and_tokens_offset_with_cp(
                total_length, response_length
            )
            for half, base in ((0, end), (1, end + chunk_size_cp)):
                lo = logits_offset[half][0] - chunks_offset[half][0]
                hi = logits_offset[half][1] - chunks_offset[half][0]
                full_tokens[base + lo : base + hi] = tokens[tokens_offset[half][0] : tokens_offset[half][1]]
            end += 2 * chunk_size_cp
        return full_tokens

    # --- cp1 and allgather-CP both build global shifted tokens the same way ---
    T_global = sum(total_lengths) if allgather_cp else T
    full_tokens = torch.zeros(T_global, dtype=torch.long, device=device)

    offset = 0
    for tokens, total_length in zip(unconcat_tokens, total_lengths, strict=False):
        full_tokens[offset : offset + total_length - 1] = tokens[1:total_length]
        offset += total_length

    # allgather-CP: slice to local chunk
    if allgather_cp:
        cp_rank = mpu.get_context_parallel_rank()
        chunk_start = cp_rank * T
        chunk_end = chunk_start + T
        if chunk_end <= T_global:
            return full_tokens[chunk_start:chunk_end].contiguous()
        local = torch.zeros(T, dtype=torch.long, device=device)
        valid = T_global - chunk_start
        if valid > 0:
            local[:valid] = full_tokens[chunk_start:]
        return local

    return full_tokens


def _fill_topp_mask_rows(
    keep: torch.Tensor,
    ids: list[int] | torch.Tensor | TensorRef,
    offsets: list[int],
    response_start: int,
    local_start: int,
    length: int,
    vocab_start: int,
    vocab_end: int,
) -> None:
    end = min(response_start + length, max(len(offsets) - 1, 0))
    if end <= response_start:
        return
    # Each CP half is contiguous. Read its support in one range, never by
    # iterating a TensorRef (which only supports contiguous slices).
    base = offsets[response_start]
    ids = ids[base : offsets[end]]
    keep[local_start : local_start + end - response_start].fill_(False)
    ids = torch.as_tensor(ids, dtype=torch.long, device="cpu")
    if ids.numel() == 0:
        return
    # Build sparse coordinates on the host, then transfer/scatter once for the
    # entire span instead of launching a fill and copy for every response row.
    counts = torch.diff(torch.tensor(offsets[response_start : end + 1], dtype=torch.long, device="cpu"))
    rows = torch.repeat_interleave(torch.arange(end - response_start, device="cpu"), counts)
    in_vocab = (ids >= vocab_start) & (ids < vocab_end)
    rows = rows[in_vocab] + local_start
    columns = ids[in_vocab] - vocab_start
    keep[rows.to(keep.device), columns.to(keep.device)] = True


def _build_topp_keep_mask(
    T: int,
    vocab_local: int,
    device: torch.device,
    top_p_token_ids: list[list[int] | torch.Tensor | TensorRef],
    top_p_token_offsets: list[list[int] | torch.Tensor | TensorRef],
    total_lengths: list[int],
    response_lengths: list[int],
    allgather_cp: bool,
) -> torch.Tensor:
    """Build a ``[T, vocab_local]`` boolean keep-mask aligned to local logits.

    For response token ``r`` of a sample, the rollout top-p nucleus is
    ``ids[offsets[r]:offsets[r + 1]]``. Rows without a recorded nucleus stay
    all-True, so only response rows with replay data are masked.
    """
    cp_size = mpu.get_context_parallel_world_size()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    vocab_start = tp_rank * vocab_local
    vocab_end = vocab_start + vocab_local

    # Only offsets are needed in full; ids stay lazy until selecting CP rows.
    top_p_token_offsets = [
        t.load().tolist() if isinstance(t, TensorRef) else t.tolist() if torch.is_tensor(t) else list(t)
        for t in top_p_token_offsets
    ]

    keep = torch.ones((T, vocab_local), dtype=torch.bool, device=device)

    if cp_size > 1 and not allgather_cp:
        local_base = 0
        for ids, offsets, total_length, response_length in zip(
            top_p_token_ids, top_p_token_offsets, total_lengths, response_lengths, strict=False
        ):
            prompt_length = total_length - response_length
            chunk_size_cp, chunks_offset, logits_offset, tokens_offset = get_logits_and_tokens_offset_with_cp(
                total_length, response_length
            )
            for half, base in ((0, local_base), (1, local_base + chunk_size_cp)):
                local_start = base + logits_offset[half][0] - chunks_offset[half][0]
                length = logits_offset[half][1] - logits_offset[half][0]
                response_start = tokens_offset[half][0] - prompt_length
                _fill_topp_mask_rows(keep, ids, offsets, response_start, local_start, length, vocab_start, vocab_end)
            local_base += 2 * chunk_size_cp
        return keep

    if allgather_cp:
        cp_rank = mpu.get_context_parallel_rank()
        chunk_start = cp_rank * T
        chunk_end = chunk_start + T
        seq_start = 0
        for ids, offsets, total_length, response_length in zip(
            top_p_token_ids, top_p_token_offsets, total_lengths, response_lengths, strict=False
        ):
            prompt_length = total_length - response_length
            logit_global_start = seq_start + prompt_length - 1
            logit_global_end = seq_start + total_length - 1
            s = max(logit_global_start, chunk_start)
            e = min(logit_global_end, chunk_end)
            if e > s:
                _fill_topp_mask_rows(
                    keep,
                    ids,
                    offsets,
                    s - logit_global_start,
                    s - chunk_start,
                    e - s,
                    vocab_start,
                    vocab_end,
                )
            seq_start += total_length
        return keep

    offset = 0
    for ids, offsets, total_length, response_length in zip(
        top_p_token_ids, top_p_token_offsets, total_lengths, response_lengths, strict=False
    ):
        end = offset + total_length
        start = end - response_length
        _fill_topp_mask_rows(keep, ids, offsets, 0, start - 1, response_length, vocab_start, vocab_end)
        offset += total_length

    return keep


def _extract_per_sample(
    log_prob_full: torch.Tensor,
    entropy_full: torch.Tensor | None,
    total_lengths: list[int],
    response_lengths: list[int],
    allgather_cp: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """Slice per-sample response log-probs/entropy from full-length 1-D tensors."""
    cp_size = mpu.get_context_parallel_world_size()
    log_probs_list: list[torch.Tensor] = []
    entropy_list: list[torch.Tensor] = []

    if cp_size > 1 and not allgather_cp:
        # zigzag CP
        pos = 0
        for total_length, response_length in zip(total_lengths, response_lengths, strict=False):
            chunk_size_cp, chunks_offset, logits_offset, _tokens_offset = get_logits_and_tokens_offset_with_cp(
                total_length, response_length
            )
            lo0 = logits_offset[0][0] - chunks_offset[0][0]
            hi0 = logits_offset[0][1] - chunks_offset[0][0]
            lo1 = logits_offset[1][0] - chunks_offset[1][0]
            hi1 = logits_offset[1][1] - chunks_offset[1][0]

            lp = torch.cat(
                [
                    log_prob_full[pos + lo0 : pos + hi0],
                    log_prob_full[pos + chunk_size_cp + lo1 : pos + chunk_size_cp + hi1],
                ],
                dim=0,
            )
            log_probs_list.append(lp)
            if entropy_full is not None:
                ent = torch.cat(
                    [
                        entropy_full[pos + lo0 : pos + hi0],
                        entropy_full[pos + chunk_size_cp + lo1 : pos + chunk_size_cp + hi1],
                    ],
                    dim=0,
                )
                entropy_list.append(ent)
            pos += 2 * chunk_size_cp

    elif allgather_cp:
        cp_rank = mpu.get_context_parallel_rank()
        local_len = log_prob_full.size(0)
        chunk_start = cp_rank * local_len
        chunk_end = chunk_start + local_len

        seq_start = 0
        for total_length, response_length in zip(total_lengths, response_lengths, strict=False):
            prompt_length = total_length - response_length
            logit_global_start = seq_start + prompt_length - 1
            logit_global_end = seq_start + total_length - 1

            s = max(logit_global_start, chunk_start)
            e = min(logit_global_end, chunk_end)
            if e <= s:
                log_probs_list.append(log_prob_full[:0])
                if entropy_full is not None:
                    entropy_list.append(entropy_full[:0])
            else:
                log_probs_list.append(log_prob_full[s - chunk_start : e - chunk_start])
                if entropy_full is not None:
                    entropy_list.append(entropy_full[s - chunk_start : e - chunk_start])
            seq_start += total_length

    else:
        # cp1
        offset = 0
        for total_length, response_length in zip(total_lengths, response_lengths, strict=False):
            end = offset + total_length
            start = end - response_length
            log_probs_list.append(log_prob_full[start - 1 : end - 1])
            if entropy_full is not None:
                entropy_list.append(entropy_full[start - 1 : end - 1])
            offset += total_length

    return log_probs_list, entropy_list


@dataclass
class DeferredLMHead:
    """Pre-LM-head hidden states and output-layer weights captured for chunked projection."""

    hidden_states: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None = None
    sequence_parallel: bool = False
    output_dtype: torch.dtype | None = None


class _FallbackGatherFromSPRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_: torch.Tensor, tp_group) -> torch.Tensor:
        ctx.tp_group = tp_group
        _, world_size = _get_vocab_parallel_rank_size(tp_group)
        if world_size == 1:
            return input_
        gathered = [torch.empty_like(input_) for _ in range(world_size)]
        dist.all_gather(gathered, input_.contiguous(), group=tp_group)
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        rank, world_size = _get_vocab_parallel_rank_size(ctx.tp_group)
        if world_size == 1:
            return grad_output, None
        grad_full = grad_output.contiguous()
        dist.all_reduce(grad_full, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        return grad_full.chunk(world_size, dim=0)[rank].contiguous(), None


class _FallbackCopyToTPRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_: torch.Tensor, tp_group) -> torch.Tensor:
        ctx.tp_group = tp_group
        return input_

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        _, world_size = _get_vocab_parallel_rank_size(ctx.tp_group)
        if world_size == 1:
            return grad_output, None
        grad_input = grad_output.clone()
        dist.all_reduce(grad_input, op=dist.ReduceOp.SUM, group=ctx.tp_group)
        return grad_input, None


def _gather_from_sp_region(hidden_states: torch.Tensor, tp_group) -> torch.Tensor:
    try:
        from megatron.core import tensor_parallel
    except ImportError:
        tensor_parallel = None
    if (
        tensor_parallel is not None
        and hasattr(tensor_parallel, "gather_from_sequence_parallel_region")
        and hasattr(mpu, "get_tensor_model_parallel_group")
        and tp_group is mpu.get_tensor_model_parallel_group()
        and tp_group is not None
    ):
        return tensor_parallel.gather_from_sequence_parallel_region(hidden_states, tensor_parallel_output_grad=True)
    return _FallbackGatherFromSPRegion.apply(hidden_states, tp_group)


def _copy_to_tp_region(hidden_states: torch.Tensor, tp_group) -> torch.Tensor:
    _, world_size = _get_vocab_parallel_rank_size(tp_group)
    if world_size <= 1:
        return hidden_states
    try:
        from megatron.core import tensor_parallel
    except ImportError:
        tensor_parallel = None
    if (
        tensor_parallel is not None
        and hasattr(tensor_parallel, "copy_to_tensor_model_parallel_region")
        and hasattr(mpu, "get_tensor_model_parallel_group")
        and tp_group is mpu.get_tensor_model_parallel_group()
        and tp_group is not None
    ):
        return tensor_parallel.copy_to_tensor_model_parallel_region(hidden_states)
    return _FallbackCopyToTPRegion.apply(hidden_states, tp_group)


def _build_response_layout(
    T: int,
    vocab_local: int,
    device: torch.device,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    allgather_cp: bool,
    top_p_token_ids: list[list[int] | torch.Tensor | TensorRef] | None = None,
    top_p_token_offsets: list[list[int] | torch.Tensor | TensorRef] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor | None]:
    """Build compact response row indices, target tokens, sample lengths, and optional top-p mask."""
    cp_size = mpu.get_context_parallel_world_size()
    row_chunks: list[torch.Tensor] = []
    token_chunks: list[torch.Tensor] = []
    sample_lengths: list[int] = []
    has_top_p = top_p_token_ids is not None and top_p_token_offsets is not None
    top_p_spans: list[tuple[int, int, int, int]] | None = [] if has_top_p else None
    compact_cursor = 0

    if cp_size > 1 and not allgather_cp:
        pos = 0
        for sample_idx, (tokens, total_length, response_length) in enumerate(
            zip(unconcat_tokens, total_lengths, response_lengths, strict=False)
        ):
            prompt_length = total_length - response_length
            chunk_size_cp, chunks_offset, logits_offset, tokens_offset = get_logits_and_tokens_offset_with_cp(
                total_length, response_length
            )
            sample_len = 0
            for half, base in ((0, pos), (1, pos + chunk_size_cp)):
                lo = logits_offset[half][0] - chunks_offset[half][0]
                hi = logits_offset[half][1] - chunks_offset[half][0]
                span_len = hi - lo
                if span_len > 0:
                    row_chunks.append(torch.arange(base + lo, base + hi, dtype=torch.long, device=device))
                    token_chunks.append(
                        tokens[tokens_offset[half][0] : tokens_offset[half][1]].to(device=device, dtype=torch.long)
                    )
                    if top_p_spans is not None:
                        top_p_spans.append(
                            (sample_idx, tokens_offset[half][0] - prompt_length, compact_cursor, span_len)
                        )
                    compact_cursor += span_len
                    sample_len += span_len
            sample_lengths.append(sample_len)
            pos += 2 * chunk_size_cp
    elif allgather_cp:
        cp_rank = mpu.get_context_parallel_rank()
        chunk_start = cp_rank * T
        chunk_end = chunk_start + T
        seq_start = 0
        for sample_idx, (tokens, total_length, response_length) in enumerate(
            zip(unconcat_tokens, total_lengths, response_lengths, strict=False)
        ):
            prompt_length = total_length - response_length
            logit_global_start = seq_start + prompt_length - 1
            logit_global_end = seq_start + total_length - 1
            s = max(logit_global_start, chunk_start)
            e = min(logit_global_end, chunk_end)
            if e <= s:
                sample_lengths.append(0)
            else:
                span_len = e - s
                row_chunks.append(torch.arange(s - chunk_start, e - chunk_start, dtype=torch.long, device=device))
                token_chunks.append(
                    tokens[(s + 1) - seq_start : (e + 1) - seq_start].to(device=device, dtype=torch.long)
                )
                if top_p_spans is not None:
                    top_p_spans.append((sample_idx, s - logit_global_start, compact_cursor, span_len))
                compact_cursor += span_len
                sample_lengths.append(span_len)
            seq_start += total_length
    else:
        offset = 0
        for sample_idx, (tokens, total_length, response_length) in enumerate(
            zip(unconcat_tokens, total_lengths, response_lengths, strict=False)
        ):
            end = offset + total_length
            start = end - response_length
            if response_length <= 0:
                sample_lengths.append(0)
            else:
                row_chunks.append(torch.arange(start - 1, end - 1, dtype=torch.long, device=device))
                token_chunks.append(
                    tokens[total_length - response_length : total_length].to(device=device, dtype=torch.long)
                )
                if top_p_spans is not None:
                    top_p_spans.append((sample_idx, 0, compact_cursor, response_length))
                compact_cursor += response_length
                sample_lengths.append(response_length)
            offset += total_length

    response_rows = torch.cat(row_chunks, dim=0) if row_chunks else torch.empty((0,), dtype=torch.long, device=device)
    response_tokens = (
        torch.cat(token_chunks, dim=0) if token_chunks else torch.empty((0,), dtype=torch.long, device=device)
    )

    top_p_keep_mask = None
    if has_top_p:
        tp_rank = mpu.get_tensor_model_parallel_rank()
        vocab_start = tp_rank * vocab_local
        vocab_end = vocab_start + vocab_local
        resolved_offsets = [
            t.load().tolist() if isinstance(t, TensorRef) else t.tolist() if torch.is_tensor(t) else list(t)
            for t in top_p_token_offsets
        ]
        top_p_keep_mask = torch.ones((compact_cursor, vocab_local), dtype=torch.bool, device=device)
        for sample_idx, resp_start, local_start, span_len in top_p_spans:
            _fill_topp_mask_rows(
                top_p_keep_mask,
                top_p_token_ids[sample_idx],
                resolved_offsets[sample_idx],
                resp_start,
                local_start,
                span_len,
                vocab_start,
                vocab_end,
            )

    return response_rows, response_tokens, sample_lengths, top_p_keep_mask


def get_log_probs_and_entropy(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    non_loss_data: bool = True,
    top_p_token_ids: list[list[int]] | None = None,
    top_p_token_offsets: list[list[int]] | None = None,
    deferred_lm_head: DeferredLMHead | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Compute per-token log-probabilities (and optionally entropy) on responses.

    When ``deferred_lm_head`` is provided, projects only response hidden states
    through the LM head in row chunks so the full ``[T, V_local]`` FP32 logits
    and gradient tensors are never materialized. Otherwise computes on the full
    ``[T, V]`` logits tensor and slices per-sample response spans.

    If rollout top-p replay is provided, the keep-mask is applied only to
    log-probabilities; entropy is always computed from the unmasked logits.
    """
    assert non_loss_data
    rollout_temperature = getattr(args, "rollout_temperature", 1.0)
    tp_group = mpu.get_tensor_model_parallel_group()
    chunk_size = args.log_probs_chunk_size
    # Keep entropy metrics, but skip saving entropy-backward activations when
    # the entropy term cannot affect the loss.
    with_entropy_grad = with_entropy and getattr(args, "entropy_coef", 0.0) != 0

    if deferred_lm_head is not None:
        device = deferred_lm_head.hidden_states.device
        vocab_local = deferred_lm_head.weight.size(0)
        if deferred_lm_head.sequence_parallel:
            full_hidden = _gather_from_sp_region(deferred_lm_head.hidden_states, tp_group).squeeze(1)
        else:
            full_hidden = deferred_lm_head.hidden_states.squeeze(1)
        T = full_hidden.size(0)

        response_rows, response_tokens, sample_lengths, top_p_keep_mask = _build_response_layout(
            T,
            vocab_local,
            device,
            unconcat_tokens,
            total_lengths,
            response_lengths,
            args.allgather_cp,
            top_p_token_ids=top_p_token_ids,
            top_p_token_offsets=top_p_token_offsets,
        )
        response_hidden = full_hidden.index_select(0, response_rows) if response_rows.numel() else full_hidden[:0]
        del full_hidden
        if not deferred_lm_head.sequence_parallel:
            response_hidden = _copy_to_tp_region(response_hidden, tp_group)

        log_prob_resp, entropy_resp = calculate_linear_log_probs_and_entropy(
            response_hidden,
            deferred_lm_head.weight,
            deferred_lm_head.bias,
            response_tokens,
            tp_group,
            with_entropy=with_entropy,
            with_entropy_grad=with_entropy_grad,
            chunk_size=chunk_size,
            log_prob_keep_mask=top_p_keep_mask,
            temperature=rollout_temperature,
            output_dtype=deferred_lm_head.output_dtype,
        )
        log_prob_resp = log_prob_resp.squeeze(-1)
        log_probs_list = list(log_prob_resp.split(sample_lengths, dim=0))
        entropy_list = list(entropy_resp.split(sample_lengths, dim=0)) if entropy_resp is not None else []
    else:
        assert logits.dtype == torch.float32, f"{logits.dtype}"
        assert len(logits.shape) == 3, f"{logits.shape}"
        assert logits.size(0) == 1, f"{logits.shape}"
        logits = logits.squeeze(0)

        # Apply rollout temperature scaling to logits to match rollout-time log-probs.
        if rollout_temperature != 1.0:
            logits = logits / rollout_temperature
        logits = logits.contiguous()
        T = logits.size(0)
        device = logits.device

        # --- build full shifted-token target tensor ---
        full_tokens = _build_shifted_tokens(
            T, device, unconcat_tokens, total_lengths, response_lengths, args.allgather_cp
        )

        # --- build top-p nucleus keep-mask (logprob only; entropy stays unmasked) ---
        top_p_keep_mask = None
        if top_p_token_ids is not None and top_p_token_offsets is not None:
            top_p_keep_mask = _build_topp_keep_mask(
                T,
                logits.size(-1),
                device,
                top_p_token_ids,
                top_p_token_offsets,
                total_lengths,
                response_lengths,
                args.allgather_cp,
            )

        # --- compute on full [T,V] logits at once via calculate_log_probs_and_entropy ---
        log_prob_full, entropy_full = calculate_log_probs_and_entropy(
            logits,
            full_tokens,
            tp_group,
            with_entropy=with_entropy,
            with_entropy_grad=with_entropy_grad,
            chunk_size=chunk_size,
            log_prob_keep_mask=top_p_keep_mask,
        )
        log_prob_full = log_prob_full.squeeze(-1)  # [T, 1] -> [T]

        # --- extract per-sample response portions ---
        log_probs_list, entropy_list = _extract_per_sample(
            log_prob_full,
            entropy_full,
            total_lengths,
            response_lengths,
            args.allgather_cp,
        )

    res = {"log_probs": log_probs_list}
    if with_entropy:
        res["entropy"] = entropy_list

    # we need to turn the all gather kv into zigzag ring attn kv
    if args.allgather_cp:
        _allgather_cp_redistribute(
            res,
            logits_local_len=T,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
        )

    return torch.empty((0,), device=device), res


def get_values(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    non_loss_data: bool = True,
) -> dict[str, list[torch.Tensor]]:
    """Extract per-token value predictions over response tokens.

    For each sample, extracts response-aligned chunks from the value head
    output and squeezes the final dimension from `[R, 1]` to `[R]`.

    Args:
        logits: Value head output with shape `[1, T, 1]`.
        args: Configuration passed to `get_responses`; temperature scaling is
            disabled for value outputs.
        unconcat_tokens: List of token tensors per sample.
        total_lengths: Total sequence lengths per sample.
        response_lengths: Response segment lengths per sample.
        with_entropy: Unused; kept for signature compatibility.
        non_loss_data: Unused; kept for signature compatibility.

    Returns:
        Dict with key "values" mapping to a list of `[R]` value tensors
        per sample.
    """
    value_list = []
    for logits_chunk, _ in get_responses(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        apply_temperature=False,
    ):
        assert logits_chunk.size(-1) == 1, f"{logits_chunk.shape}"
        value_list.append(logits_chunk.squeeze(-1))

    res = {
        "values": value_list,
    }

    if args.allgather_cp:
        _allgather_cp_redistribute(
            res,
            logits_local_len=logits.size(1),
            total_lengths=total_lengths,
            response_lengths=response_lengths,
        )

    return torch.empty((0,), device=logits.device), res


def apply_opd_kl_to_advantages(
    args: Namespace,
    rollout_data: RolloutBatch,
    advantages: list[torch.Tensor],
    student_log_probs: list[torch.Tensor] | None,
) -> None:
    """Apply on-policy distillation KL penalty to advantages.

    Computes reverse KL (student_logp - teacher_logp) and adds weighted penalty
    to advantages in-place. This is orthogonal to the base advantage estimator.

    Args:
        args: Configuration containing `use_opd` and `opd_kl_coef`.
        rollout_data: Dict containing "teacher_log_probs".
        advantages: List of advantage tensors to modify in-place.
        student_log_probs: List of student log-probability tensors.

    References:
        https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/distillation/train_on_policy.py
    """

    if student_log_probs is None:
        return

    teacher_log_probs = rollout_data.get("teacher_log_probs")
    if teacher_log_probs is None:
        raise ValueError(f"OPD with opd_type='{args.opd_type}' requires teacher_log_probs, but it is missing.")

    device = student_log_probs[0].device
    teacher_log_probs = [t.to(device=device) for t in teacher_log_probs]

    reverse_kls = []
    for i, adv in enumerate(advantages):
        reverse_kl = student_log_probs[i] - teacher_log_probs[i]
        advantages[i] = adv - args.opd_kl_coef * reverse_kl
        reverse_kls.append(reverse_kl)

    # Store reverse KL for logging
    rollout_data["opd_reverse_kl"] = reverse_kls


def compute_advantages_and_returns(args: Namespace, rollout_data: RolloutBatch) -> None:
    """Compute advantages and returns in-place based on `args.advantage_estimator`.

    This function extracts rewards, log-probs, values, and masks from
    `rollout_data`, computes KL divergences, then applies the chosen advantage
    estimator. Supported methods: "grpo", "gspo", "cispo", "ppo",
    "reinforce_plus_plus", and "reinforce_plus_plus_baseline". When
    `args.normalize_advantages` is True, advantages are whitened across the
    data-parallel-with-context-parallel group using masked statistics.

    Early returns if both `log_probs` and `values` are None (intermediate
    pipeline stages).

    If ``args.custom_advantage_function_path`` is set, it is called after KL computation
    and must populate ``rollout_data["advantages"]`` and
    ``rollout_data["returns"]``.

    Args:
        args: Configuration specifying estimator type, KL coefficient,
            normalization settings, and other hyperparameters.
        rollout_data: Dict containing input lists ("log_probs", "ref_log_probs",
            "rewards", "values", "response_lengths", "loss_masks",
            "total_lengths"). Modified in-place to add "advantages" and
            "returns" keys, each mapping to lists of tensors per sample.
    """
    rollout_log_probs: list[torch.Tensor] | None = rollout_data.get("rollout_log_probs")
    log_probs: list[torch.Tensor] | None = (
        rollout_log_probs if args.use_rollout_logprobs else rollout_data.get("log_probs")
    )
    ref_log_probs: list[torch.Tensor] = rollout_data.get("ref_log_probs")
    rewards: list[float] = rollout_data.get("rewards")
    values: None | list[torch.Tensor] = rollout_data.get("values")
    response_lengths: list[int] = rollout_data.get("response_lengths")
    loss_masks: list[torch.Tensor] = rollout_data.get("loss_masks")
    total_lengths: list[int] = rollout_data.get("total_lengths")
    # return when not the last pp stage.
    if not mpu.is_pipeline_last_stage():
        return

    if args.kl_coef == 0 or not log_probs:
        # when kl_coef is 0, we won't compute ref_log_prob
        xs = log_probs or rollout_log_probs or values
        kl = [torch.zeros_like(x, dtype=torch.float32, device=x.device) for x in xs]
    else:
        kl = [
            compute_approx_kl(
                log_probs[i],
                ref_log_probs[i],
                kl_loss_type=args.kl_loss_type,
            )
            for i in range(len(log_probs))
        ]
    rollout_data["kl"] = kl

    if args.custom_advantage_function_path is not None:
        custom_adv_fn = load_function(args.custom_advantage_function_path)
        custom_adv_fn(args, rollout_data)
        advantages, returns = rollout_data["advantages"], rollout_data["returns"]

    elif args.advantage_estimator in ["grpo", "gspo", "cispo"]:
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_grpo_returns(rewards, kl)
        # TODO: is the copy necessary?
        advantages = [r for r in returns]

    elif args.advantage_estimator == "ppo":
        old_rewards = rewards
        rewards = []
        kl_coef = -args.kl_coef
        cp_rank = mpu.get_context_parallel_rank()
        for reward, per_token_kl in zip(old_rewards, kl, strict=False):
            token_level_rewards = per_token_kl * kl_coef
            if cp_rank == 0:
                token_level_rewards[-1] += reward
            rewards.append(token_level_rewards)
        advantages, returns = get_advantages_and_returns_batch(
            total_lengths, response_lengths, values, rewards, args.gamma, args.lambd
        )

    elif args.advantage_estimator == "reinforce_plus_plus":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_reinforce_plus_plus_returns(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            response_lengths=response_lengths,
            total_lengths=total_lengths,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
        )
        advantages = [r for r in returns]

    elif args.advantage_estimator == "reinforce_plus_plus_baseline":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        advantages = get_reinforce_plus_plus_baseline_advantages(
            rewards=rewards,
            kl=kl,
            kl_coef=args.kl_coef,
        )
        returns = advantages

    else:
        raise NotImplementedError(f"advantage_estimator {args.advantage_estimator} is not supported. ")

    # Apply on-policy distillation KL penalty to advantages (orthogonal to advantage estimator)
    if args.use_opd:
        apply_opd_kl_to_advantages(
            args=args,
            rollout_data=rollout_data,
            advantages=advantages,
            student_log_probs=log_probs,
        )

    # TODO: OpenRLHF always does advantages normalization but veRL doesn't seem to do it.
    if args.normalize_advantages:
        all_advs = torch.cat(advantages)
        cp_size = mpu.get_context_parallel_world_size()
        if cp_size == 1:
            all_masks = torch.cat(loss_masks)
        else:
            mask_chunks = []
            for i in range(len(advantages)):
                total_len = total_lengths[i]
                response_len = response_lengths[i]
                prompt_len = total_len - response_len
                _, _, _, token_offsets = get_logits_and_tokens_offset_with_cp(total_len, response_len)

                # Convert global offsets to response-space offsets
                s0, e0 = token_offsets[0]
                s1, e1 = token_offsets[1]
                res_s0, res_e0 = max(0, s0 - prompt_len), max(0, e0 - prompt_len)
                res_s1, res_e1 = max(0, s1 - prompt_len), max(0, e1 - prompt_len)

                local_mask_parts = []
                full_mask = loss_masks[i]
                if res_e0 > res_s0:
                    local_mask_parts.append(full_mask[res_s0:res_e0])
                if res_e1 > res_s1:
                    local_mask_parts.append(full_mask[res_s1:res_e1])

                # Concatenate the parts to form the final mask chunk for this rank and this sequence
                local_mask_chunk = (
                    torch.cat(local_mask_parts)
                    if local_mask_parts
                    else torch.tensor([], device=all_advs.device, dtype=full_mask.dtype)
                )
                mask_chunks.append(local_mask_chunk)

            all_masks = torch.cat(mask_chunks)

        assert (
            all_advs.size() == all_masks.size()
        ), f"Shape mismatch before whitening: advantages {all_advs.size()}, masks {all_masks.size()}"
        # `all_advs` / `all_masks` only cover the tokens this CP rank owns, so the
        # statistics must be reduced over the DP group *with* context parallel.
        # The CP-excluding group makes every CP rank whiten its own zigzag slice
        # with its own mean/var, i.e. the two halves of one sequence get
        # different affine transforms.
        #
        # This has to stay unconditional: a CP rank can legitimately own zero
        # response tokens (prompt-heavy sequences put both of its chunks inside
        # the prompt), and skipping the collective on just that rank would
        # desync the all_reduce. `distributed_masked_whiten` handles an empty
        # local tensor — it contributes 0 to the reduced sums.
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)

        whitened_advs_flat = distributed_masked_whiten(
            all_advs,
            all_masks,
            process_group=dp_cp_group,
            shift_mean=True,
        )
        chunk_lengths = [chunk.size(0) for chunk in advantages]
        advantages = list(torch.split(whitened_advs_flat, chunk_lengths))

    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns


def vanilla_tis_function(
    args,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)
    tis = torch.exp(old_log_probs - rollout_log_probs)
    tis_abs = (torch.exp(old_log_probs - rollout_log_probs) - 1).abs()
    tis_weights = importance_weights(tis, mode="tis", low=args.tis_clip_low, high=args.tis_clip)
    tis_clipfrac = (tis_weights != tis).float()
    metrics = {
        "tis": tis.clone().detach(),
        "tis_clipfrac": tis_clipfrac.clone().detach(),
        "tis_abs": tis_abs.clone().detach(),
    }
    # --get-mismatch-metrics alone only reports the metrics; the weights change the loss only with --use-tis.
    if args.use_tis:
        pg_loss = pg_loss * tis_weights
    return pg_loss, loss_masks, metrics


def icepop_function(
    args,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)
    ice_ratio = torch.exp(old_log_probs - rollout_log_probs)
    ice_abs = (torch.exp(old_log_probs - rollout_log_probs) - 1).abs()
    ice_weight = importance_weights(ice_ratio, mode="mis", low=args.tis_clip_low, high=args.tis_clip)
    ice_clipfrac = (ice_weight != ice_ratio).float()
    metrics = {
        "tis": ice_ratio.clone().detach(),
        "tis_clipfrac": ice_clipfrac.clone().detach(),
        "tis_abs": ice_abs.clone().detach(),
    }
    # --get-mismatch-metrics alone only reports the metrics; the weights change the loss only with --use-tis.
    if args.use_tis:
        pg_loss = pg_loss * ice_weight
    return pg_loss, loss_masks, metrics


def _slice_allgather_response_rows(
    values: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    logits_local_len: int,
) -> list[torch.Tensor]:
    """Slice full per-sample `[R, ...]` response tensors to this rank's rows under
    allgather-CP, mirroring the allgather branch of `get_responses`."""
    cp_rank = mpu.get_context_parallel_rank()
    chunk_start = cp_rank * logits_local_len
    chunk_end = chunk_start + logits_local_len

    sliced = []
    seq_start = 0
    for value, total_length, response_length in zip(values, total_lengths, response_lengths, strict=True):
        prompt_length = total_length - response_length
        logit_global_start = seq_start + prompt_length - 1
        logit_global_end = seq_start + total_length - 1

        s = max(logit_global_start, chunk_start)
        e = min(logit_global_end, chunk_end)
        sliced.append(value[0:0] if e <= s else value[s - logit_global_start : e - logit_global_start])
        seq_start += total_length
    return sliced


def get_score_centering_terms(args, batch, logits):
    """Compute per-token centering corrections and head-mass diagnostics.

    With top-p replay, sum over the complete recorded support. Otherwise use
    the paper's top-k approximation. Redistribute the scalar correction before
    multiplying by zigzag-CP advantages.
    """
    total_lengths, response_lengths = batch["total_lengths"], batch["response_lengths"]
    if args.rollout_top_p < 1:
        if batch.get("rollout_top_p_log_probs") is None or batch.get("rollout_log_probs") is None:
            raise ValueError("Top-p score centering requires complete sampler top-p and sampled-token logprobs.")
        get_rollout_top_p_logprob_kwargs(args, batch)
        # Ragged replay data remains complete on CPU across CP ranks. Slice row
        # indices first, then gather only the supports consumed by this rank.
        row_indices = [torch.arange(length) for length in response_lengths]
        allgather_cp = args.allgather_cp and mpu.get_context_parallel_world_size() > 1
        if allgather_cp:
            row_indices = _slice_allgather_response_rows(row_indices, total_lengths, response_lengths, logits.size(1))
        else:
            row_indices = [
                slice_log_prob_with_cp(indices, total, response)
                for indices, total, response in zip(row_indices, total_lengths, response_lengths, strict=True)
            ]
        weighting = get_score_centering_is_config(args)
        res = {"sc_correction": [], "sc_sampler_head_mass": [], "sc_train_head_mass": []}
        for (rows, _), indices, ids, offsets, q in zip(
            get_responses(
                logits,
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                apply_temperature=False,
            ),
            row_indices,
            batch["rollout_top_p_token_ids"],
            batch["rollout_top_p_token_offsets"],
            batch["rollout_top_p_log_probs"],
            strict=True,
        ):
            if isinstance(offsets, TensorRef):
                offsets = offsets.load()
            offsets = torch.as_tensor(offsets, device="cpu", dtype=torch.long)
            # Coalesce adjacent row supports, preserving zigzag/allgather CP
            # order while avoiding a filesystem read per response token.
            starts, ends = offsets[indices], offsets[indices + 1]
            lengths = ends - starts
            nonempty = starts != ends
            starts, ends = starts[nonempty], ends[nonempty]
            # Determine contiguous read ranges in bulk. Scalar tensor indexing
            # here otherwise performs two CPU dispatches per response token.
            boundary = starts[1:] != ends[:-1]
            first = torch.ones(min(len(starts), 1), dtype=torch.bool)
            spans = list(
                zip(
                    starts[torch.cat((first, boundary))].tolist(),
                    ends[torch.cat((boundary, first))].tolist(),
                    strict=True,
                )
            )
            local_offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).to(logits.device)
            head_ids, q = [
                (
                    torch.cat([torch.as_tensor(value[start:end]) for start, end in spans]) if spans else torch.empty(0)
                ).to(device=logits.device, dtype=dtype)
                for value, dtype in ((ids, torch.long), (q, torch.float32))
            ]
            p = calculate_ragged_log_probs(
                rows, head_ids, local_offsets, mpu.get_tensor_model_parallel_group(), args.rollout_temperature
            )
            row_ids = torch.repeat_interleave(torch.arange(len(rows), device=logits.device), lengths.to(logits.device))
            with torch.no_grad():
                coefficients = q.exp() * importance_weights((p - q).exp(), **weighting)
                q_mass = q.new_zeros(len(rows)).scatter_add_(0, row_ids, q.exp())
                p_mass = p.new_zeros(len(rows)).scatter_add_(0, row_ids, p.exp())
                # Match the head/tail path's centered scalar convention.
                # The complete support has no tail: rho = 1, alpha = w(1),
                # matching score_centering_correction's zero-tail case.
                # Sum_a stop_gradient(p_a) * grad(log p_a) == 0 on the
                # complete replay support, so this baseline preserves the
                # original weighted score gradient (including TIS/MIS).
                alpha = importance_weights(torch.ones_like(q_mass), **weighting)
                residual = coefficients - alpha[row_ids] * p.exp()
            correction = p.new_zeros(len(rows)).scatter_add_(0, row_ids, residual * p)
            for key, value in zip(res, (correction, q_mass, p_mass), strict=True):
                res[key].append(value)
        if allgather_cp:
            _allgather_cp_redistribute(
                res, logits_local_len=logits.size(1), total_lengths=total_lengths, response_lengths=response_lengths
            )
        return {key: torch.cat(values) for key, values in res.items()}
    ids, sampler_head = batch.get("rollout_topk_token_ids"), batch.get("rollout_topk_log_probs")
    if ids is None or sampler_head is None or batch.get("rollout_log_probs") is None:
        raise ValueError("Score centering requires sampler top-k ids, top-k logprobs, and sampled-token logprobs.")
    allgather_cp = args.allgather_cp and mpu.get_context_parallel_world_size() > 1
    if allgather_cp:
        ids = _slice_allgather_response_rows(ids, total_lengths, response_lengths, logits.size(1))
        sampler_head = _slice_allgather_response_rows(sampler_head, total_lengths, response_lengths, logits.size(1))
    else:
        # Resident values were CP-sliced by the actor. Disk references stay full
        # until this microbatch, then read only this rank's zigzag response rows.
        def local_heads(values):
            return [
                (
                    (
                        value[:]
                        if mpu.get_context_parallel_world_size() == 1
                        else slice_log_prob_with_cp(value, total, response)
                    )
                    if isinstance(value, TensorRef)
                    else value
                )
                for value, total, response in zip(values, total_lengths, response_lengths, strict=True)
            ]

        ids, sampler_head = local_heads(ids), local_heads(sampler_head)
    weighting = get_score_centering_is_config(args)
    res = {"sc_correction": [], "sc_sampler_head_mass": [], "sc_train_head_mass": []}
    for (rows, _), head_ids, q in zip(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            apply_temperature=False,
        ),
        ids,
        sampler_head,
        strict=True,
    ):
        head_ids = head_ids.to(device=logits.device, dtype=torch.long, non_blocking=True)
        q = q.to(device=logits.device, non_blocking=True)
        p = calculate_topk_log_probs(
            rows,
            head_ids,
            mpu.get_tensor_model_parallel_group(),
            chunk_size=args.log_probs_chunk_size,
            temperature=args.rollout_temperature,
        )
        correction, q_mass, p_mass = score_centering_correction(p, q, **weighting)
        for key, value in zip(res, (correction, q_mass, p_mass), strict=True):
            res[key].append(value)
    if allgather_cp:
        _allgather_cp_redistribute(
            res, logits_local_len=logits.size(1), total_lengths=total_lengths, response_lengths=response_lengths
        )
    return {key: torch.cat(values) for key, values in res.items()}


def policy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute policy loss (PPO/GSPO, CISPO or REINFORCE) and metrics.

    Computes current log-probabilities and entropy from model logits, then
    calculates the configured policy gradient loss. For GSPO, gathers
    full sequences via context-parallel all-gather before computing per-sample
    KL. Optionally applies TIS (Truncated Importance Sampling) correction and
    adds score centering and a KL loss term if configured.

    Args:
        args: Configuration controlling advantage estimator, clipping thresholds,
            entropy/KL coefficients, and TIS settings.
        batch: Mini-batch containing "advantages", "log_probs" (old policy),
            "unconcat_tokens", "response_lengths", "total_lengths", "loss_masks",
            and optionally "ref_log_probs" and "rollout_log_probs".
        logits: Policy logits with shape `[1, T, V]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and `metrics`
        is a dict containing detached scalars: "loss", "pg_loss",
        "entropy_loss", "pg_clipfrac", "ppo_kl". Additional keys "kl_loss",
        "tis", "ois", "tis_clipfrac" are included when the respective features
        are enabled.
    """
    pg_loss_type = get_pg_loss_type(args)
    use_score_centering = getattr(args, "use_score_centering", False)
    advantages = torch.cat(batch["advantages"], dim=0)
    old_log_probs = batch["rollout_log_probs"] if args.use_rollout_logprobs else batch.get("log_probs")

    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]

    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=True,
        deferred_lm_head=batch.get("_deferred_lm_head"),
        **get_rollout_top_p_logprob_kwargs(args, batch),
    )

    log_probs = log_probs_and_entropy["log_probs"]
    # Snapshot the per-sample policy log-probs for the train debug dump (no-op
    # unless capture is enabled). Must run before the torch.cat below rebinds
    # `log_probs` to a single concatenated tensor.
    _maybe_capture_log_probs(batch, log_probs)
    if not args.use_rollout_logprobs and not old_log_probs:
        old_log_probs = [log_prob.detach() for log_prob in log_probs]
    train_log_probs_for_tis = batch.get("log_probs")
    if pg_loss_type == "reinforce" or not train_log_probs_for_tis:
        train_log_probs_for_tis = [log_prob.detach() for log_prob in log_probs]

    # Pre-gather log probs if needed by OPSM or GSPO to avoid duplicate gathering
    need_full_log_probs = args.use_opsm or args.advantage_estimator == "gspo"

    full_log_probs = None
    full_old_log_probs = None
    if need_full_log_probs:
        full_log_probs = [
            all_gather_with_cp(log_prob, total_length, response_length)
            for log_prob, total_length, response_length in zip(
                log_probs, total_lengths, response_lengths, strict=False
            )
        ]
        full_old_log_probs = [
            all_gather_with_cp(old_log_prob, total_length, response_length)
            for old_log_prob, total_length, response_length in zip(
                old_log_probs, total_lengths, response_lengths, strict=False
            )
        ]

    # Compute OPSM mask if enabled
    if args.use_opsm:
        opsm_mask, opsm_clipfrac = compute_opsm_mask(
            args=args,
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            advantages=batch["advantages"],
            loss_masks=batch["loss_masks"],
        )

    # Compute KL divergence (GSPO uses sequence-level KL, others use per-token KL)
    if args.advantage_estimator == "gspo":
        ppo_kl = compute_gspo_kl(
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            local_log_probs=log_probs,
            loss_masks=batch["loss_masks"],
        )
        old_log_probs = torch.cat(old_log_probs, dim=0)
        log_probs = torch.cat(log_probs, dim=0)
    else:
        old_log_probs = torch.cat(old_log_probs, dim=0)
        log_probs = torch.cat(log_probs, dim=0)
        ppo_kl = old_log_probs - log_probs

    if pg_loss_type == "reinforce":
        pg_loss = -advantages.detach() * log_probs
        pg_clipfrac = torch.zeros_like(log_probs)
    elif pg_loss_type == "cispo":
        pg_loss, pg_clipfrac = compute_cispo_loss(ppo_kl, log_probs, advantages, args.eps_clip, args.eps_clip_high)
    else:
        pg_loss, pg_clipfrac = compute_policy_loss(
            ppo_kl,
            advantages,
            args.eps_clip,
            args.eps_clip_high,
            eps_clip_c=args.eps_clip_c,
        )

    if args.use_opsm:
        pg_loss = pg_loss * opsm_mask

    # Apply off-policy correction using importance sampling if enabled
    if args.get_mismatch_metrics or args.use_tis:
        # NOTE:
        # `tis_func` may apply rejection-sampling style masking (RS) and return `modified_response_masks`.
        # We rebuild `sum_of_sample_mean` with those masks to correct denominators for loss/backprop.
        #
        # However, mismatch/TIS/RS metrics (e.g., "truncate_fraction") are often defined over the
        # *pre-RS* valid tokens. If we aggregate metrics with `modified_response_masks`, the rejected
        # tokens are excluded from the denominator and the metric can be artificially driven to 0.
        # Keep a copy of the original reducer (based on `batch["loss_masks"]`) for metric aggregation.
        sum_of_sample_mean_for_mismatch_metrics = sum_of_sample_mean

        assert "rollout_log_probs" in batch, "rollout_log_probs must be provided for TIS"

        ois = (-ppo_kl).exp()
        tis_kwargs = {
            "args": args,
            "pg_loss": pg_loss,
            "train_log_probs": train_log_probs_for_tis,
            "rollout_log_probs": batch["rollout_log_probs"],
            "loss_masks": batch["loss_masks"],
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
        }

        if args.custom_tis_function_path is not None:
            tis_func = load_function(args.custom_tis_function_path)
        else:
            tis_func = vanilla_tis_function
        pg_loss, modified_response_masks, tis_metrics = tis_func(**tis_kwargs)

        # [decouple IS and rejection] Rebuild sum_of_sample_mean with
        # modified_response_masks for numerator correction (rejected tokens
        # zeroed in pg_loss). Denominators stay the precomputed per-rollout
        # totals from ``rollout_mask_sums`` (based on original loss_masks) —
        # same normalizer as the outer reducer, so pg_loss and the rest of the
        # reported metrics live in the same per-rollout-mean space.
        sum_of_sample_mean = get_sum_of_sample_mean(
            total_lengths,
            response_lengths,
            modified_response_masks,
            batch["rollout_mask_sums"],
            args.calculate_per_token_loss,
        )

    sc_terms = {}
    if use_score_centering:
        # Add the correction AFTER weighting the sampled score. The head/tail
        # coefficients already contain the same IS rule and must not be weighted twice.
        sc_terms = get_score_centering_terms(args, batch, logits)
        pg_loss = pg_loss + advantages.detach() * sc_terms["sc_correction"]
        with torch.no_grad():
            sampled_ratio = (log_probs - torch.cat(batch["rollout_log_probs"])).exp()
            sc_terms["sc_importance_weight"] = importance_weights(sampled_ratio, **get_score_centering_is_config(args))

    # Determine pg_loss reducer: use custom if specified, otherwise default
    if getattr(args, "custom_pg_loss_reducer_function_path", None) is not None:
        custom_pg_loss_reducer_func = load_function(args.custom_pg_loss_reducer_function_path)
        # Determine which loss_masks to use for pg_loss reducer
        pg_loss_masks = modified_response_masks if (args.get_mismatch_metrics or args.use_tis) else batch["loss_masks"]
        pg_loss_reducer = custom_pg_loss_reducer_func(
            total_lengths, response_lengths, pg_loss_masks, args.calculate_per_token_loss
        )
    else:
        pg_loss_reducer = sum_of_sample_mean

    pg_loss = pg_loss_reducer(pg_loss)
    pg_clipfrac = sum_of_sample_mean(pg_clipfrac)
    ppo_kl = sum_of_sample_mean(ppo_kl)

    # entropy loss
    entropy = log_probs_and_entropy["entropy"]
    entropy = torch.cat(entropy, dim=0)
    entropy_loss = sum_of_sample_mean(entropy)

    loss = pg_loss - args.entropy_coef * entropy_loss

    if args.use_kl_loss:
        ref_log_probs = batch["ref_log_probs"]
        ref_log_probs = torch.cat(ref_log_probs, dim=0)
        importance_ratio = None
        if args.use_unbiased_kl:
            importance_ratio = torch.exp(log_probs - old_log_probs)
        kl = compute_approx_kl(
            log_probs,
            ref_log_probs,
            kl_loss_type=args.kl_loss_type,
            importance_ratio=importance_ratio,
        )
        kl_loss = sum_of_sample_mean(kl)

        loss = loss + args.kl_loss_coef * kl_loss

    # make sure the gradient could backprop correctly.
    if log_probs.numel() == 0:
        loss = loss + 0 * logits.sum() + 0 * log_probs.sum()

    train_rollout_logprob_abs_diff = None
    if "rollout_log_probs" in batch and batch["rollout_log_probs"]:
        rollout_log_probs = torch.cat(batch["rollout_log_probs"], dim=0)
        log_probs_to_compare = log_probs if args.use_rollout_logprobs or use_score_centering else old_log_probs
        train_rollout_logprob_abs_diff = sum_of_sample_mean((log_probs_to_compare - rollout_log_probs).abs())

    reported_loss = {
        "loss": loss.clone().detach(),
        "pg_loss": pg_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "pg_clipfrac": pg_clipfrac.clone().detach(),
        "ppo_kl": ppo_kl.clone().detach(),
    }

    for key, value in sc_terms.items():
        reported_loss[key] = sum_of_sample_mean(value.detach())

    if train_rollout_logprob_abs_diff is not None:
        reported_loss["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diff.clone().detach()

    if args.use_kl_loss:
        reported_loss["kl_loss"] = kl_loss.clone().detach()

    if args.get_mismatch_metrics or args.use_tis:
        # Aggregate mismatch/TIS/RS related metrics with the *pre-RS* masks.
        # See comment above where `sum_of_sample_mean_for_mismatch_metrics` is defined.
        reported_loss["ois"] = sum_of_sample_mean_for_mismatch_metrics(ois).clone().detach()
        # Assume all metrics are already cloned and detached
        for metric_key, metric_value in tis_metrics.items():
            key_name = f"{metric_key}"
            reported_loss[key_name] = sum_of_sample_mean_for_mismatch_metrics(metric_value)

    if args.use_opsm:
        reported_loss["opsm_clipfrac"] = opsm_clipfrac

    # Add OPD metrics if available
    if batch.get("opd_reverse_kl"):
        opd_reverse_kl = torch.cat(batch["opd_reverse_kl"], dim=0)
        reported_loss["opd_reverse_kl"] = sum_of_sample_mean(opd_reverse_kl).clone().detach()

    return loss, reported_loss


def value_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute clipped value loss and metrics.

    Extracts current value predictions from `logits`, compares them against
    stored old values with clipping, and computes the maximum of clipped and
    unclipped squared errors (PPO-style value clipping).

    Args:
        args: Configuration containing `value_clip` threshold.
        batch: Mini-batch with "values" (old predictions), "returns",
            "unconcat_tokens", "total_lengths", and "response_lengths".
        logits: Value head output with shape `[1, T, 1]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and
        `metrics` contains detached scalars "value_loss" and "value_clipfrac".
    """
    old_values = torch.cat(batch["values"], dim=0)

    _, values = get_values(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
    )
    values = torch.cat([value.flatten() for value in values["values"]], dim=0)

    returns = torch.cat(batch["returns"], dim=0)

    values_clipfrac = torch.abs(values - old_values) > args.value_clip
    values_clipped = old_values + (values - old_values).clamp(-args.value_clip, args.value_clip)
    surr1 = (values_clipped - returns) ** 2
    surr2 = (values - returns) ** 2
    loss = torch.max(surr1, surr2)

    loss = sum_of_sample_mean(loss)
    values_clipfrac = sum_of_sample_mean(values_clipfrac.float())

    # make sure the gradient could backprop correctly.
    if values.numel() == 0:
        loss += 0 * values.sum()

    reported_loss = {
        "value_loss": loss.clone().detach(),
        "value_clipfrac": values_clipfrac.clone().detach(),
    }

    return loss, reported_loss


def sft_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute supervised fine-tuning loss over response tokens.

    Computes log-probabilities of the ground-truth tokens in the response
    segments and returns the negative log-likelihood as the loss.

    Args:
        args: Configuration (passed through to helpers).
        batch: Mini-batch with "unconcat_tokens", "response_lengths", and
            "total_lengths".
        logits: Policy logits with shape `[1, T, V]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `metrics` contains a single detached
        scalar "loss".
    """
    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]

    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=False,
        deferred_lm_head=batch.get("_deferred_lm_head"),
    )

    log_probs = log_probs_and_entropy["log_probs"]
    log_probs = torch.cat(log_probs, dim=0)
    loss = -sum_of_sample_mean(log_probs)

    # make sure the gradient could backprop correctly.
    if log_probs.numel() == 0:
        loss = loss + 0 * logits.sum() + 0 * log_probs.sum()

    return (
        loss,
        {
            "loss": loss.clone().detach(),
        },
    )


def loss_function(
    args: Namespace,
    batch: RolloutBatch,
    num_microbatches: int,
    step_global_batch_size: int,
    logits: torch.Tensor,
) -> tuple[torch.Tensor, int | torch.Tensor, dict[str, list[str] | torch.Tensor]]:
    """Dispatch to the configured loss and rescale for Megatron integration.

    Selects one of "policy_loss", "value_loss", "sft_loss", or a custom loss
    function based on `args.loss_type`, computes the loss and metrics, then
    rescales the loss by micro-batch and parallelism factors to integrate with
    Megatron's gradient accumulation.

    Args:
        args: Configuration specifying `loss_type`, `calculate_per_token_loss`,
            and optionally `custom_loss_function_path`.
        batch: Mini-batch with "loss_masks", "response_lengths", and other
            keys required by the selected loss function.
        num_microbatches: Number of gradient accumulation steps.
        step_global_batch_size: Sample count for the current training step
            (total across DP). Replaces the legacy ``args.global_batch_size``
            fallback so the train side stops depending on "every DP rank holds
            the same N samples".
        logits: Model outputs (policy or value head).

    Returns:
        Tuple of `(scaled_loss, normalizer, logging_dict)` where:
        - `scaled_loss` is the loss tensor (scalar) rescaled for Megatron.
        - `normalizer` is `num_tokens` (scalar tensor) if
          `args.calculate_per_token_loss` is True, else `1` (int).
        - `logging_dict` has keys "keys" (list of str metric names) and
          "values" (1D tensor: [count, metric1, metric2, ...]).
    """
    num_tokens = sum([torch.clamp_min(loss_mask.sum(), 1) for loss_mask in batch["loss_masks"]])

    sum_of_sample_mean = get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        batch["rollout_mask_sums"],
        args.calculate_per_token_loss,
    )

    match args.loss_type:
        case "policy_loss":
            func = policy_loss_function
        case "value_loss":
            func = value_loss_function
        case "sft_loss":
            func = sft_loss_function
        case "custom_loss":
            func = load_function(args.custom_loss_function_path)
        case _:
            raise ValueError(f"Unknown loss type: {args.loss_type}")

    if args.recompute_loss_function:
        loss, log = checkpoint(func, args, batch, logits, sum_of_sample_mean, use_reentrant=False)
    else:
        loss, log = func(args, batch, logits, sum_of_sample_mean)

    # With allgather-CP, some CP ranks may have no loss-contributing tokens (e.g., all
    # padding). Without this, gradient doesn't flow through their attention path, so
    # the CP gather's backward (reduce-scatter) is not called, deadlocking other CP
    # ranks that call it. Adding this zero loss forces autograd to traverse the full
    # graph on every rank without changing gradient values.
    if args.allgather_cp and mpu.get_context_parallel_world_size() > 1:
        loss = loss + 0 * logits.sum()

    # Here we need to divide by cp_size because to cancel the multiply in Megatron.
    if not args.calculate_per_token_loss:
        loss = (
            loss
            * num_microbatches
            / step_global_batch_size
            * mpu.get_data_parallel_world_size(with_context_parallel=True)
        )
    else:
        loss = loss * mpu.get_context_parallel_world_size()

    return (
        loss,
        (num_tokens if args.calculate_per_token_loss else torch.ones((), dtype=torch.int64, device=logits.device)),
        {
            "keys": list(log.keys()),
            # values[0] is the consumer's reporting denominator after
            # all-reduce. For per-token-loss it must equal step total tokens
            # (only known by summing per-mb num_tokens across mbs / DP). For
            # per-rollout-mean it is a constant — ``step_global_batch_size`` —
            # so we leave a 0 placeholder here and let ``train_one_step``
            # substitute the constant directly, instead of routing it through
            # per-mb fractions.
            # Keep GPU scalars on device. Constructing a tensor from their
            # Python list reads them back individually and synchronizes CUDA.
            "values": torch.stack(
                [
                    (
                        num_tokens.detach()
                        if args.calculate_per_token_loss
                        else torch.zeros((), dtype=torch.int64, device=logits.device)
                    ),
                ]
                + [
                    (
                        value.detach().reshape(()).to(logits.device)
                        if isinstance(value, torch.Tensor)
                        else torch.full((), value, device=logits.device)
                    )
                    for value in log.values()
                ],
            ),
        },
    )
