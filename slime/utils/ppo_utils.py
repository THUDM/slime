# Adapt from https://github.com/OpenRLHF/OpenRLHF/blob/10c733694ed9fbb78a0a2ff6a05efc7401584d46/openrlhf/models/utils.py
# and https://github.com/OpenRLHF/OpenRLHF/blob/10c733694ed9fbb78a0a2ff6a05efc7401584d46/openrlhf/trainer/ppo_utils/experience_maker.py

from argparse import Namespace

import torch
import torch.distributed as dist
import torch.nn.functional as F


def get_pg_loss_type(args):
    """Resolve the PG objective while preserving legacy launch configurations."""
    configured = getattr(args, "pg_loss_type", None)
    sc = getattr(args, "use_score_centering", False)
    estimator = getattr(args, "advantage_estimator", None)
    objective = configured or ("reinforce" if sc else "cispo" if estimator == "cispo" else "ppo")
    if sc and objective != "reinforce":
        raise ValueError("--use-score-centering requires --pg-loss-type reinforce.")
    if configured is not None and estimator in ("gspo", "cispo"):
        if objective != ("ppo" if estimator == "gspo" else "cispo"):
            raise ValueError(f"--pg-loss-type {objective} cannot combine with --advantage-estimator {estimator}.")
    return objective


def importance_weights(ratio, mode="none", low=None, high=None):
    """Token-wise IS weights shared by TIS/IcePop and score centering."""
    if mode == "none":
        return torch.ones_like(ratio)
    if mode == "tis":
        return ratio.clamp(min=0.0 if low is None else low, max=2.0 if high is None else high)
    if mode == "mis":
        low = 0.5 if low is None else low
        high = 5.0 if high is None else high
        return torch.where((ratio >= low) & (ratio <= high), ratio, 0.0)
    raise ValueError(f"Unknown importance sampling mode: {mode}")


class _VocabParallelTopKLogProbs(torch.autograd.Function):
    """Top-k logprobs with bounded FP32 workspace in forward AND backward.

    Saving autograd's exp/gather intermediates for every row chunk retains
    O(N * V_p) FP32 activations despite chunking. Save the original logits
    (no copy), ids, and two scalars per row instead, and recompute softmax
    chunks in backward. The single Function also avoids a full [N, V_p]
    slice-backward allocation for each chunk.
    """

    @staticmethod
    def forward(ctx, logits, token_ids, process_group, chunk_size, temperature):
        n, vocab_size = logits.shape
        rank, _ = _get_vocab_parallel_rank_size(process_group)
        vocab_start = rank * vocab_size
        chunk_size = chunk_size if chunk_size > 0 else max(n, 1)
        output = torch.empty(token_ids.shape, device=logits.device, dtype=torch.float32)
        maxima = torch.empty((n, 1), device=logits.device, dtype=torch.float32)
        denominators = torch.empty_like(maxima)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            # Always own the workspace: in-place operations must not modify
            # FP32 inputs or their views. Cast before temperature scaling.
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            if temperature != 1.0:
                work.div_(temperature)
            maximum = work.max(dim=-1, keepdim=True).values
            _maybe_all_reduce(maximum, dist.ReduceOp.MAX, process_group)
            ids = token_ids[start:end]
            local_mask = (ids >= vocab_start) & (ids < vocab_start + vocab_size)
            local_ids = (ids - vocab_start).clamp(0, vocab_size - 1)
            targets = work.gather(-1, local_ids).masked_fill_(~local_mask, 0.0)
            _maybe_all_reduce(targets, dist.ReduceOp.SUM, process_group)
            work.sub_(maximum).exp_()
            denominator = work.sum(dim=-1, keepdim=True)
            _maybe_all_reduce(denominator, dist.ReduceOp.SUM, process_group)
            # Normalize over the full distributed vocabulary.
            output[start:end] = (targets - maximum) - denominator.log()
            maxima[start:end] = maximum
            denominators[start:end] = denominator
            del work
        ctx.save_for_backward(logits, token_ids, maxima, denominators)
        ctx.chunk_size = chunk_size
        ctx.temperature = temperature
        ctx.vocab_start = vocab_start
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits, token_ids, maxima, denominators = ctx.saved_tensors
        n, vocab_size = logits.shape
        # Allocate the returned gradient once, in the input dtype. All softmax
        # and scatter accumulation stays FP32 within a bounded row chunk.
        grad_input = torch.empty_like(logits)
        for start in range(0, n, ctx.chunk_size):
            end = min(start + ctx.chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            if ctx.temperature != 1.0:
                work.div_(ctx.temperature)
            work.sub_(maxima[start:end]).exp_().div_(denominators[start:end])
            grad = grad_output[start:end].float()
            work.mul_(-grad.sum(dim=-1, keepdim=True))
            ids = token_ids[start:end]
            local_mask = (ids >= ctx.vocab_start) & (ids < ctx.vocab_start + vocab_size)
            local_ids = (ids - ctx.vocab_start).clamp(0, vocab_size - 1)
            work.scatter_add_(-1, local_ids, grad.masked_fill(~local_mask, 0.0))
            if ctx.temperature != 1.0:
                work.div_(ctx.temperature)
            grad_input[start:end] = work
            del work
        # Every TP rank differentiates the replicated loss. No backward
        # all-reduce: that would multiply the gradient by the TP world size.
        return grad_input, None, None, None, None


def calculate_topk_log_probs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    process_group,
    chunk_size: int = -1,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Full-vocab-normalized log-probs at arbitrary token ids under vocab parallelism.

    Args:
        logits: `[N, V_p]` local vocab shard, cast to FP32 per row chunk
            before the softmax math.
        token_ids: `[N, k]` global token ids.
        temperature: Divisor applied to the logits after the per-chunk FP32 cast,
            matching the RL log-prob path's cast-then-scale order.

    Returns `[N, k]` FP32 log-probs; first-order gradients flow to the local
    logits shard only. Saved state shares the original logits storage plus
    O(N * k + N) ids/normalizers; FP32 workspace is O(chunk_size * V_p).
    """
    return _VocabParallelTopKLogProbs.apply(logits, token_ids, process_group, chunk_size, temperature)


class _VocabParallelRaggedLogProbs(torch.autograd.Function):
    """Normalize only over the recorded support, without gathering the vocabulary."""

    @staticmethod
    def forward(ctx, logits, token_ids, offsets, process_group, temperature):
        n, vocab_size = logits.shape
        rank, world_size = _get_vocab_parallel_rank_size(process_group)
        if ((token_ids < 0) | (token_ids >= vocab_size * world_size)).any():
            raise ValueError("Top-p replay token ids are outside the model vocabulary.")
        rows = torch.repeat_interleave(torch.arange(n, device=logits.device), offsets.diff())
        local_ids = token_ids - rank * vocab_size
        local = (local_ids >= 0) & (local_ids < vocab_size)
        local_ids = local_ids.clamp(0, vocab_size - 1)
        values = logits[rows, local_ids].float().div_(temperature).masked_fill_(~local, 0)
        _maybe_all_reduce(values, dist.ReduceOp.SUM, process_group)
        maxima = values.new_full((n,), -torch.inf)
        maxima.scatter_reduce_(0, rows, values, reduce="amax", include_self=True)
        values = values - maxima[rows]
        probs = values.exp()
        denominators = values.new_zeros(n).scatter_add_(0, rows, probs)
        log_probs = values - denominators[rows].log()
        probs.div_(denominators[rows])
        ctx.save_for_backward(rows, local_ids, local, probs)
        ctx.shape, ctx.dtype, ctx.temperature = logits.shape, logits.dtype, temperature
        return log_probs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        rows, local_ids, local, probs = ctx.saved_tensors
        row_sum = grad_output.new_zeros(ctx.shape[0]).scatter_add_(0, rows, grad_output)
        grad = (grad_output - probs * row_sum[rows]) / ctx.temperature
        grad_input = torch.zeros(ctx.shape, device=grad.device, dtype=ctx.dtype)
        grad_input.index_put_((rows[local], local_ids[local]), grad[local].to(ctx.dtype), accumulate=True)
        return grad_input, None, None, None, None


def calculate_ragged_log_probs(logits, token_ids, offsets, process_group, temperature=1.0):
    """Return flat logprobs normalized over each row's complete replay support.

    Empty spans are allowed for masked environment tokens. TP ranks hold local
    vocabulary shards; only the selected logits are reduced across ranks.
    """
    return _VocabParallelRaggedLogProbs.apply(logits, token_ids, offsets, process_group, temperature)


@torch.compile(dynamic=True)
def compute_approx_kl(
    log_probs: torch.Tensor,
    log_probs_base: torch.Tensor,
    kl_loss_type: str,
    importance_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute the approximate KL divergence between two distributions.
    Schulman blog: http://joschu.net/blog/kl-approx.html

    Args:
        log_probs: Log probabilities of the new distribution.
        log_probs_base: Log probabilities of the base distribution.
        kl_loss_type: Type of KL estimator (k1, k2, k3, low_var_kl).
        importance_ratio: Optional IS ratio (π_θ/π_old) for unbiased KL estimation.
    """
    log_ratio = log_probs.float() - log_probs_base.float()

    if kl_loss_type == "k1":
        kl = log_ratio
    elif kl_loss_type == "k2":
        kl = log_ratio**2 / 2.0
    elif kl_loss_type in ["k3", "low_var_kl"]:
        # The non negative kl approximation in
        # http://joschu.net/blog/kl-approx.html
        # Besides non negative, it is also unbiased and have lower variance.
        log_ratio = -log_ratio
        kl = log_ratio.exp() - 1 - log_ratio
    else:
        raise ValueError(f"Unknown kl_loss_type: {kl_loss_type}")

    # Apply IS ratio for unbiased KL estimation (DeepSeek-V3.2)
    if importance_ratio is not None:
        kl = importance_ratio * kl

    # Clamp only for low_var_kl for numerical stability
    if kl_loss_type == "low_var_kl":
        kl = torch.clamp(kl, min=-10, max=10)

    return kl


def compute_opsm_mask(
    args: Namespace,
    full_log_probs: list[torch.Tensor],
    full_old_log_probs: list[torch.Tensor],
    advantages: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Off-Policy Sequence Masking (OPSM) mask.

    Args:
        args: Configuration containing `opsm_delta` threshold.
        full_log_probs: Current policy log-probs per sample.
        full_old_log_probs: Old policy log-probs per sample.
        advantages: Advantage values per sample.
        loss_masks: Loss masks per sample.

    Returns:
        Tuple of `(opsm_mask, opsm_clipfrac)` where `opsm_mask` is a
        concatenated tensor of per-token masks and
        `opsm_clipfrac` is the count of masked sequences.
    """
    opsm_mask_list = []
    device = advantages[0].device
    opsm_clipfrac = torch.tensor(0.0, device=device)

    for full_log_prob, full_old_log_prob, advantage, loss_mask in zip(
        full_log_probs, full_old_log_probs, advantages, loss_masks, strict=False
    ):
        # Calculate sequence-level KL
        seq_kl = ((full_old_log_prob - full_log_prob) * loss_mask).sum() / torch.clamp_min(loss_mask.sum(), 1)

        # Create mask: 0 if (advantage < 0 and seq_kl > delta), else 1
        mask = ((advantage < 0) & (seq_kl > args.opsm_delta)).float()
        opsm_clipfrac += mask.sum() / torch.clamp_min(loss_mask.sum(), 1)

        opsm_mask_list.append(1 - mask)

    opsm_mask = torch.cat(opsm_mask_list, dim=0)
    return opsm_mask, opsm_clipfrac


def compute_gspo_kl(
    full_log_probs: list[torch.Tensor],
    full_old_log_probs: list[torch.Tensor],
    local_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
) -> torch.Tensor:
    """Compute GSPO-style per-sequence KL divergence.

    Args:
        full_log_probs: Current policy log-probs per sample (full or CP-local).
        full_old_log_probs: Old policy log-probs per sample (full or CP-local).
        local_log_probs: Local (CP-local) log-probs for expansion shape reference.
        loss_masks: Loss masks per sample.

    Returns:
        Concatenated tensor of per-token KL values where each token in a
        sequence has the same KL value (the sequence-level KL).
    """
    # Compute sequence-level KL and expand to per-token
    ppo_kl = [
        ((old_logprob - log_prob) * loss_mask).sum() / torch.clamp_min(loss_mask.sum(), 1)
        for log_prob, old_logprob, loss_mask in zip(full_log_probs, full_old_log_probs, loss_masks, strict=False)
    ]
    ppo_kl = [kl.expand_as(log_prob) for kl, log_prob in zip(ppo_kl, local_log_probs, strict=False)]
    ppo_kl = torch.cat(ppo_kl, dim=0)

    return ppo_kl


@torch.compile(dynamic=True)
def compute_policy_loss(
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    eps_clip_high: float,
    eps_clip_c: float | None = None,
):
    ratio = (-ppo_kl).exp()
    pg_losses1 = -ratio * advantages
    pg_losses2 = -ratio.clamp(1 - eps_clip, 1 + eps_clip_high) * advantages
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)
    clipfrac = torch.gt(pg_losses2, pg_losses1).float()

    if eps_clip_c is not None:
        assert (
            eps_clip_c > 1.0
        ), f"The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0, but get the value: {eps_clip_c}."
        pg_losses3 = -eps_clip_c * advantages
        clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
        pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    else:
        pg_losses = clip_pg_losses1

    return pg_losses, clipfrac


@torch.compile(dynamic=True)
def compute_cispo_loss(
    ppo_kl: torch.Tensor,
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    eps_clip_high: float,
):
    """CISPO loss from MiniMax-M1 (https://arxiv.org/abs/2506.13585, Eq. 4-5):
    ``-sg(clip(ratio, 1 - eps_clip, 1 + eps_clip_high)) * advantages * log_probs``.

    Unlike PPO, the IS ratio is clipped under stop-gradient and the gradient flows
    through ``log_probs``, so clipped tokens still contribute gradient. The bounds
    reuse the delta-from-1 convention of ``compute_policy_loss``; canonical CISPO
    disables the lower bound (``eps_clip >= 1.0``).
    """
    ratio = (-ppo_kl).exp()
    ratio_truncated = torch.clamp(ratio, min=1.0 - eps_clip, max=1.0 + eps_clip_high)
    pg_losses = -ratio_truncated.detach() * advantages * log_probs
    clipfrac = (ratio_truncated != ratio).float()
    return pg_losses, clipfrac


def _maybe_all_reduce(tensor: torch.Tensor, op: dist.ReduceOp, process_group) -> None:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=op, group=process_group)


def _get_vocab_parallel_rank_size(process_group) -> tuple[int, int]:
    if process_group is not None and hasattr(process_group, "rank") and hasattr(process_group, "size"):
        return process_group.rank(), process_group.size()
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(group=process_group), dist.get_world_size(group=process_group)
    return 0, 1


class _VocabParallelLogProbEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        log_prob_keep_mask: torch.Tensor | None,
        process_group,
        with_entropy: bool,
        with_entropy_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with_entropy_grad = with_entropy and with_entropy_grad
        vocab_parallel_logits = vocab_parallel_logits.float()
        seq_len, vocab_parallel_size = vocab_parallel_logits.shape
        rank, _world_size = _get_vocab_parallel_rank_size(process_group)
        vocab_start_index = rank * vocab_parallel_size
        vocab_end_index = vocab_start_index + vocab_parallel_size

        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target_1d = (target - vocab_start_index).clone()
        masked_target_1d[target_mask] = 0
        arange_1d = torch.arange(seq_len, device=vocab_parallel_logits.device)

        def vocab_parallel_softmax(
            logits: torch.Tensor,
            inplace: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            logits_max = logits.max(dim=-1, keepdim=True).values
            _maybe_all_reduce(logits_max, dist.ReduceOp.MAX, process_group)
            # Subtract the max for numerical stability. When ``inplace`` is set, the
            # caller passed a scratch buffer it owns, so overwrite it instead of
            # allocating another [seq_len, vocab] tensor.
            normalized_logits = logits.sub_(logits_max) if inplace else logits - logits_max
            # The normalized logit at the target position is the log-prob numerator;
            # gather it (a small copy) before the in-place ``exp_`` destroys it.
            predicted_logits = normalized_logits.view(-1, vocab_parallel_size)[arange_1d, masked_target_1d]
            # Reuse the ``normalized_logits`` storage for exp and softmax so the whole
            # softmax costs a single [seq_len, vocab] buffer instead of three.
            exp_logits = normalized_logits.exp_()
            sum_exp_logits = exp_logits.sum(dim=-1, keepdim=True)
            _maybe_all_reduce(sum_exp_logits, dist.ReduceOp.SUM, process_group)
            softmax = exp_logits.div_(sum_exp_logits)
            return predicted_logits, sum_exp_logits, softmax, logits_max

        entropy = vocab_parallel_logits.new_zeros((0,))
        entropy_softmax = vocab_parallel_logits.new_empty((0,))
        sum_softmax_times_logits = vocab_parallel_logits.new_empty((0,))

        def sum_softmax_logits(softmax: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
            if softmax.is_cuda:
                # Avoid materializing the full [seq_len, vocab] product buffer.
                return torch.einsum("ij,ij->i", softmax, logits).unsqueeze(-1)
            return (softmax * logits).sum(dim=-1, keepdim=True)

        if log_prob_keep_mask is None:
            predicted_logits, log_prob_sum_exp_logits, log_prob_softmax, log_prob_logits_max = vocab_parallel_softmax(
                vocab_parallel_logits
            )
            if with_entropy:
                entropy_softmax = log_prob_softmax
                sum_softmax_times_logits = sum_softmax_logits(entropy_softmax, vocab_parallel_logits)
                _maybe_all_reduce(sum_softmax_times_logits, dist.ReduceOp.SUM, process_group)
                entropy = log_prob_logits_max + log_prob_sum_exp_logits.log() - sum_softmax_times_logits
                entropy = entropy.squeeze(dim=-1)
        else:
            if with_entropy:
                _entropy_predicted_logits, entropy_sum_exp_logits, entropy_softmax, entropy_logits_max = (
                    vocab_parallel_softmax(vocab_parallel_logits)
                )
                sum_softmax_times_logits = sum_softmax_logits(entropy_softmax, vocab_parallel_logits)
                _maybe_all_reduce(sum_softmax_times_logits, dist.ReduceOp.SUM, process_group)
                entropy = entropy_logits_max + entropy_sum_exp_logits.log() - sum_softmax_times_logits
                entropy = entropy.squeeze(dim=-1)

            local_target_rows = torch.nonzero(~target_mask, as_tuple=False).squeeze(-1)
            log_prob_logits = vocab_parallel_logits.masked_fill(~log_prob_keep_mask, float("-inf"))
            if local_target_rows.numel() > 0:
                log_prob_logits[local_target_rows, masked_target_1d[local_target_rows]] = vocab_parallel_logits[
                    local_target_rows, masked_target_1d[local_target_rows]
                ]
            # ``log_prob_logits`` is an owned scratch buffer here, so let the softmax
            # consume it in place rather than allocating another copy.
            predicted_logits, log_prob_sum_exp_logits, log_prob_softmax, _log_prob_logits_max = vocab_parallel_softmax(
                log_prob_logits, inplace=True
            )

        predicted_logits = predicted_logits.masked_fill_(target_mask, 0.0).unsqueeze(-1)
        _maybe_all_reduce(predicted_logits, dist.ReduceOp.SUM, process_group)
        log_prob = predicted_logits - log_prob_sum_exp_logits.log()

        if not with_entropy_grad:
            ctx.mark_non_differentiable(entropy)

        ctx.with_entropy_grad = with_entropy_grad
        # Metric-only entropy still returns values, but does not need the
        # full-vocab entropy tensors kept alive for backward.
        saved_entropy_softmax = entropy_softmax if with_entropy_grad else vocab_parallel_logits.new_empty((0,))
        saved_sum_softmax_times_logits = (
            sum_softmax_times_logits if with_entropy_grad else vocab_parallel_logits.new_empty((0,))
        )
        saved_logits = vocab_parallel_logits if with_entropy_grad else vocab_parallel_logits.new_empty((0,))
        ctx.save_for_backward(
            log_prob_softmax,
            target_mask,
            masked_target_1d,
            saved_entropy_softmax,
            saved_sum_softmax_times_logits,
            saved_logits,
        )
        return log_prob, entropy

    @staticmethod
    def backward(
        ctx, grad_log_prob: torch.Tensor | None, grad_entropy: torch.Tensor | None
    ) -> tuple[torch.Tensor, None, None, None, None, None]:
        (
            log_prob_softmax,
            target_mask,
            masked_target_1d,
            entropy_softmax,
            sum_softmax_times_logits,
            vocab_parallel_logits,
        ) = ctx.saved_tensors

        if grad_log_prob is None:
            raise RuntimeError(
                "_VocabParallelLogProbEntropy expected a materialized grad_log_prob. "
                "Do not call ctx.set_materialize_grads(False)."
            )

        grad_entropy_input = None
        if ctx.with_entropy_grad and grad_entropy is not None and grad_entropy.numel() > 0:
            # In the unmasked path, entropy_softmax aliases log_prob_softmax.
            # Build entropy grad before mutating log_prob_softmax below.
            grad_entropy_input = sum_softmax_times_logits - vocab_parallel_logits
            grad_entropy_input.mul_(entropy_softmax)
            grad_entropy_input.mul_(grad_entropy.reshape(-1, 1))

        vocab_parallel_size = log_prob_softmax.size(-1)
        grad_input = log_prob_softmax.neg_()
        grad_2d = grad_input.view(-1, vocab_parallel_size)
        arange_1d = torch.arange(grad_2d.size(0), device=grad_2d.device)
        target_update = (~target_mask).to(dtype=grad_2d.dtype)
        grad_2d[arange_1d, masked_target_1d] += target_update
        grad_input.mul_(grad_log_prob.reshape(-1, 1))

        if grad_entropy_input is not None:
            grad_input.add_(grad_entropy_input)

        return grad_input, None, None, None, None, None


def _calculate_log_probs_and_entropy_chunk(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    tp_group,
    *,
    with_entropy: bool,
    with_entropy_grad: bool = True,
    log_prob_keep_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    log_prob, entropy = _VocabParallelLogProbEntropy.apply(
        logits,
        tokens,
        log_prob_keep_mask,
        tp_group,
        with_entropy,
        with_entropy_grad,
    )
    if not with_entropy:
        entropy = None
    return log_prob, entropy


def get_grpo_returns(
    rewards: torch.Tensor,
    kl: list[torch.Tensor],
):
    returns = []
    for i in range(len(rewards)):
        returns.append(torch.ones_like(kl[i]) * rewards[i])
    return returns


def get_reinforce_plus_plus_returns(
    rewards: torch.Tensor,
    kl: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    response_lengths: list[int],
    total_lengths: list[int],
    kl_coef: float,
    gamma: float,
) -> list[torch.Tensor]:
    """
    Calculates discounted returns for REINFORCE++ (https://arxiv.org/pdf/2501.03262)

    Args:
        rewards (Tensor): A tensor of scalar rewards for each sequence.
        kl (List[Tensor]): List of per-token KL divergence tensors for sequence chunks.
        loss_masks (List[Tensor]): List of response-only loss masks for each full sequence.
        response_lengths (List[int]): The full length of each response sequence.
        total_lengths (List[int]): The full length of each sequence (prompt + response).
        kl_coef (float): Coefficient for the KL penalty.
        gamma (float): The discount factor.

    Returns:
        List[torch.Tensor]: A list of return (G_t) tensors for the
                            local sequence chunks owned by the current GPU rank.
    """
    from megatron.core import mpu

    cp_size = mpu.get_context_parallel_world_size()

    token_level_rewards = []
    for i in range(len(rewards)):
        local_kl_chunk = kl[i]
        total_len, response_len = total_lengths[i], response_lengths[i]

        if cp_size > 1:
            # Step 1,2:Gather all chunks and token_offsets from all ranks and reconstruct the full response tensor by splitting and placing each part
            from slime.backends.megatron_utils.cp_utils import all_gather_with_cp

            full_kl_response = all_gather_with_cp(local_kl_chunk, total_len, response_len)
        else:
            full_kl_response = local_kl_chunk

        # Step 3: Compute returns on full response kl tensor.
        full_mask = loss_masks[i]
        assert full_mask.sum().item() > 0, f"Sequence at index {i} is fully masked."
        masked_kl = full_kl_response * full_mask
        rewards_for_seq = -kl_coef * masked_kl
        last_idx = full_mask.nonzero(as_tuple=True)[0][-1]
        rewards_for_seq[last_idx] += rewards[i]
        token_level_rewards.append(rewards_for_seq)

    if not token_level_rewards:
        return []

    max_len = max(rewards_for_seq.size(0) for rewards_for_seq in token_level_rewards)
    padded_rewards = token_level_rewards[0].new_zeros(len(token_level_rewards), max_len)
    for i, rewards_for_seq in enumerate(token_level_rewards):
        padded_rewards[i, : rewards_for_seq.size(0)] = rewards_for_seq

    padded_returns = chunked_discounted_returns(padded_rewards, gamma)

    final_returns_chunks = []
    for i, returns_for_seq in enumerate(padded_returns):
        returns_for_seq = returns_for_seq[: token_level_rewards[i].size(0)]
        if cp_size > 1:
            from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

            total_len, response_len = total_lengths[i], response_lengths[i]
            local_returns_chunk = slice_log_prob_with_cp(returns_for_seq, total_len, response_len)
        else:
            local_returns_chunk = returns_for_seq

        final_returns_chunks.append(local_returns_chunk)

    return final_returns_chunks


def get_reinforce_plus_plus_baseline_advantages(
    rewards: torch.Tensor,
    kl: list[torch.Tensor],
    kl_coef: float,
) -> list[torch.Tensor]:
    """
    Calculates the unwhitened advantages for the REINFORCE++-baseline algorithm.
    Broadcasting the scalar (reward - group_baseline) to each token.

    Args:
        rewards (Tensor): A tensor of scalar rewards, where the group-wise
                                baseline has already been subtracted.
        kl (list[Tensor]): A list of per-token KL divergence tensors. Used to
                                 get the shape for broadcasting.
        kl_coef (float): Coefficient for the KL penalty.

    Returns:
        list[Tensor]: A list of tensors containing the unwhitened advantages.
    """
    # Broadcast to get unwhitened advantages
    unwhitened_advantages = [
        torch.ones_like(kl_tensor) * reward_val - kl_coef * kl_tensor
        for kl_tensor, reward_val in zip(kl, rewards, strict=False)
    ]

    return unwhitened_advantages


def get_advantages_and_returns_batch(
    total_lengths,
    response_lengths,
    values_list,
    rewards_list,
    gamma,
    lambd,
    chunked: bool = True,
):
    """
    Batched GAE with CP support.
    Input:
        total_lengths:     list[int], each sample's total_len
        response_lengths:  list[int], each sample's response_len
        values_list:       list[Tensor], each shape = [resp_len_i]
        rewards_list:      list[Tensor], same shape
    Output:
        advantages_list:   list[Tensor], each shape = [resp_len_i]
        returns_list:      list[Tensor], same shape
    """

    from megatron.core import mpu

    with torch.no_grad():
        B = len(response_lengths)
        assert B == len(values_list)
        assert B == len(rewards_list)

        cp_size = mpu.get_context_parallel_world_size()
        device = values_list[0].device
        dtype = values_list[0].dtype

        if cp_size > 1:
            from slime.backends.megatron_utils.cp_utils import all_gather_with_cp

            full_values_list = []
            full_rewards_list = []

            for total_len, resp_len, v, r in zip(
                total_lengths, response_lengths, values_list, rewards_list, strict=False
            ):
                full_v = all_gather_with_cp(v, total_len, resp_len)
                full_r = all_gather_with_cp(r, total_len, resp_len)
                full_values_list.append(full_v)
                full_rewards_list.append(full_r)

            # full_values_list[i].shape = [total_len_i]
        else:
            full_values_list = values_list
            full_rewards_list = rewards_list

        # pad to max_len for batched GAE
        max_len = max(response_lengths)

        full_values = torch.zeros(B, max_len, device=device, dtype=dtype)
        full_rewards = torch.zeros(B, max_len, device=device, dtype=dtype)

        for i in range(B):
            L = response_lengths[i]
            full_values[i, :L] = full_values_list[i][:L]
            full_rewards[i, :L] = full_rewards_list[i][:L]

        if not chunked:
            full_advantages, full_returns = vanilla_gae(
                rewards=full_rewards,
                values=full_values,
                gamma=gamma,
                lambd=lambd,
            )
        else:
            full_advantages, full_returns = chunked_gae(
                rewards=full_rewards,
                values=full_values,
                gamma=gamma,
                lambd=lambd,
            )

        advantages_list = []
        returns_list = []

        if cp_size > 1:
            from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

            for total_len, resp_len, adv_row, ret_row in zip(
                total_lengths,
                response_lengths,
                full_advantages,
                full_returns,
                strict=False,
            ):
                adv_full = adv_row  # shape = [resp_len_i padded to max_len]
                ret_full = ret_row

                adv_sliced = slice_log_prob_with_cp(adv_full[:resp_len], total_len, resp_len)
                ret_sliced = slice_log_prob_with_cp(ret_full[:resp_len], total_len, resp_len)

                advantages_list.append(adv_sliced)
                returns_list.append(ret_sliced)

        else:
            for i in range(B):
                L = response_lengths[i]
                advantages_list.append(full_advantages[i, :L])
                returns_list.append(full_returns[i, :L])

    return advantages_list, returns_list


def vanilla_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lambd: float,
):
    B, T = rewards.shape
    device = rewards.device
    dtype = rewards.dtype

    lastgaelam = torch.zeros(B, device=device, dtype=dtype)
    adv_rev = []

    for t in reversed(range(T)):
        next_value = values[:, t + 1] if t < T - 1 else 0.0
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        lastgaelam = delta + gamma * lambd * lastgaelam
        adv_rev.append(lastgaelam)

    full_advantages = torch.stack(adv_rev[::-1], dim=1)  # [B, max_len]
    full_returns = full_advantages + values  # [B, max_len]
    return full_advantages, full_returns


def chunked_discounted_returns(
    rewards: torch.Tensor,
    discount: float,
    chunk_size: int = 128,
) -> torch.Tensor:
    """
    Compute discounted returns using a parallel scan within fixed-size chunks.

    This reduces the sequential dependency length from O(T) to O(T / chunk_size),
    while keeping chunk computations fully parallelizable (O(C^2) per chunk).

    Args:
        rewards (Tensor): [B, T] reward sequence.
        discount (float): Discount factor applied at each step.
        chunk_size (int): sequence chunk length for parallel scan.

    Returns:
        Tensor: [B, T] discounted returns.
    """
    assert rewards.ndim == 2
    B, T = rewards.shape

    device = rewards.device
    dtype = rewards.dtype

    # Reformulate the backward recurrence as a forward scan on the reversed
    # sequence: S[i] = rewards[i] + discount * S[i - 1].
    rewards_rev = torch.flip(rewards, dims=[1])

    if T % chunk_size != 0:
        pad = chunk_size - (T % chunk_size)
        rewards_rev = F.pad(rewards_rev, (0, pad))
    else:
        pad = 0

    B, T_pad = rewards_rev.shape
    n_chunks = T_pad // chunk_size
    rewards_chunks = rewards_rev.view(B, n_chunks, chunk_size)

    idx = torch.arange(chunk_size, device=device)
    row = idx[:, None]
    col = idx[None, :]
    diff = col - row

    M = torch.zeros(chunk_size, chunk_size, device=device, dtype=dtype)
    mask = diff >= 0

    if discount == 0.0:
        M[mask & (diff == 0)] = 1.0
    else:
        M[mask] = discount ** diff[mask].to(dtype)

    if discount == 0.0:
        pow_vec = torch.zeros(chunk_size, device=device, dtype=dtype)
    else:
        pow_vec = discount ** torch.arange(1, chunk_size + 1, device=device, dtype=dtype)

    rewards_flat = rewards_chunks.reshape(B * n_chunks, chunk_size)
    S_local_flat = rewards_flat @ M
    S_local_chunks = S_local_flat.view(B, n_chunks, chunk_size)

    lengths = [chunk_size] * n_chunks
    if pad > 0:
        lengths[-1] = chunk_size - pad

    S_rev = rewards_rev.new_zeros(B, T_pad)
    s_prev = torch.zeros(B, device=device, dtype=dtype)

    for c in range(n_chunks):
        Lc = lengths[c]
        start = c * chunk_size
        end = start + Lc

        S_local = S_local_chunks[:, c, :Lc]
        S_global = S_local + s_prev.unsqueeze(1) * pow_vec[:Lc]

        S_rev[:, start:end] = S_global
        s_prev = S_global[:, -1]

    if pad > 0:
        S_rev = S_rev[:, :T]

    return torch.flip(S_rev, dims=[1])


def chunked_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lambd: float,
    chunk_size: int = 128,
):
    """Compute Generalized Advantage Estimation using a chunked scan."""
    assert rewards.ndim == 2 and values.ndim == 2
    B, T = rewards.shape
    assert values.shape == (B, T)

    next_values = torch.cat(
        [values[:, 1:], torch.zeros(B, 1, device=values.device, dtype=values.dtype)],
        dim=1,
    )
    deltas = rewards + gamma * next_values - values
    advantages = chunked_discounted_returns(deltas, gamma * lambd, chunk_size)
    returns = advantages + values

    return advantages, returns


class _ChunkedLogProbEntropy(torch.autograd.Function):
    """Recompute row chunks in backward instead of retaining full-vocab softmaxes.

    A single autograd node also allocates the full logits gradient only once;
    independently differentiable chunks otherwise need a second full-size
    allocation when their gradients are joined.
    """

    @staticmethod
    def forward(ctx, logits, tokens, keep_mask, tp_group, with_entropy, with_entropy_grad, chunk_size):
        log_prob = torch.empty((logits.size(0), 1), device=logits.device, dtype=torch.float32)
        entropy = log_prob.new_empty((logits.size(0),) if with_entropy else (0,))
        for start in range(0, logits.size(0), chunk_size):
            end = min(start + chunk_size, logits.size(0))
            values, entropies = _calculate_log_probs_and_entropy_chunk(
                logits[start:end],
                tokens[start:end],
                tp_group,
                with_entropy=with_entropy,
                with_entropy_grad=with_entropy_grad,
                log_prob_keep_mask=None if keep_mask is None else keep_mask[start:end],
            )
            log_prob[start:end] = values
            if with_entropy:
                entropy[start:end] = entropies
        ctx.save_for_backward(logits, tokens, keep_mask)
        ctx.tp_group = tp_group
        ctx.with_entropy_grad = with_entropy and with_entropy_grad
        ctx.chunk_size = chunk_size
        if not ctx.with_entropy_grad:
            ctx.mark_non_differentiable(entropy)
        return log_prob, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_prob, grad_entropy):
        logits, tokens, keep_mask = ctx.saved_tensors
        grad_input = torch.empty_like(logits)
        for start in range(0, logits.size(0), ctx.chunk_size):
            end = min(start + ctx.chunk_size, logits.size(0))
            with torch.enable_grad():
                chunk = logits[start:end].detach().requires_grad_()
                values, entropies = _calculate_log_probs_and_entropy_chunk(
                    chunk,
                    tokens[start:end],
                    ctx.tp_group,
                    with_entropy=ctx.with_entropy_grad,
                    with_entropy_grad=ctx.with_entropy_grad,
                    log_prob_keep_mask=None if keep_mask is None else keep_mask[start:end],
                )
                outputs, gradients = [values], [grad_log_prob[start:end]]
                if ctx.with_entropy_grad:
                    outputs.append(entropies)
                    gradients.append(grad_entropy[start:end])
                (gradient,) = torch.autograd.grad(outputs, chunk, grad_outputs=gradients)
            grad_input[start:end] = gradient
            del gradient, outputs, gradients, values, entropies, chunk
        return grad_input, None, None, None, None, None, None


def calculate_log_probs_and_entropy(
    logits,
    tokens,
    tp_group,
    with_entropy: bool = False,
    chunk_size: int = -1,
    log_prob_keep_mask=None,
    with_entropy_grad: bool = True,
):
    logits = logits.contiguous()
    entropy = None
    if logits.size(0) != 0:
        if chunk_size > 0:
            log_prob, entropy = _ChunkedLogProbEntropy.apply(
                logits, tokens, log_prob_keep_mask, tp_group, with_entropy, with_entropy_grad, chunk_size
            )
            if not with_entropy:
                entropy = None
        else:
            log_prob, entropy = _calculate_log_probs_and_entropy_chunk(
                logits,
                tokens,
                tp_group,
                with_entropy=with_entropy,
                with_entropy_grad=with_entropy_grad,
                log_prob_keep_mask=log_prob_keep_mask,
            )
    else:
        log_prob = logits.new_zeros((0,))
        if with_entropy:
            entropy = logits.new_zeros((0,))

    return log_prob, entropy


def _project_logits_chunk(
    hidden_chunk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    output_dtype: torch.dtype | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    if output_dtype == torch.float32 and hidden_chunk.dtype != torch.float32:
        if hidden_chunk.is_cuda and weight.is_cuda and hidden_chunk.dtype == weight.dtype:
            if bias is not None:
                logits_chunk = torch.addmm(bias.float(), hidden_chunk, weight.t(), out_dtype=torch.float32)
            else:
                logits_chunk = torch.mm(hidden_chunk, weight.t(), out_dtype=torch.float32)
        else:
            logits_chunk = F.linear(
                hidden_chunk.float(),
                weight.float(),
                None if bias is None else bias.float(),
            )
    else:
        logits_chunk = F.linear(hidden_chunk, weight, bias)
        if output_dtype is not None and logits_chunk.dtype != output_dtype:
            logits_chunk = logits_chunk.to(dtype=output_dtype)

    if logits_chunk.dtype != torch.float32:
        logits_chunk = logits_chunk.float()
    if temperature != 1.0:
        logits_chunk.div_(temperature)
    return logits_chunk


class _ChunkedLinearLogProbEntropy(torch.autograd.Function):
    """Stream LM-head projection into vocab-parallel log-prob/entropy row chunks.

    Avoids materializing the full ``[T, V_local]`` FP32 logits and gradient tensors.
    Saves only caller-owned ``[N, H]`` hidden states plus ``O(N)`` per-row softmax
    normalizers so backward needs no vocabulary reductions or TP collectives.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        tokens: torch.Tensor,
        keep_mask: torch.Tensor | None,
        tp_group,
        with_entropy: bool,
        with_entropy_grad: bool,
        chunk_size: int,
        temperature: float,
        output_dtype: torch.dtype | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with_entropy_grad = bool(with_entropy and with_entropy_grad)
        n = hidden_states.size(0)
        vocab_local = weight.size(0)
        rank, _ = _get_vocab_parallel_rank_size(tp_group)
        vocab_start = rank * vocab_local
        vocab_end = vocab_start + vocab_local
        step = chunk_size if chunk_size > 0 else max(n, 1)

        device = hidden_states.device
        log_prob = torch.empty((n, 1), device=device, dtype=torch.float32)
        entropy = log_prob.new_empty((n,) if with_entropy else (0,))
        lp_maxima = torch.empty((n, 1), device=device, dtype=torch.float32)
        lp_denominators = torch.empty((n, 1), device=device, dtype=torch.float32)
        ent_sum_p_z = log_prob.new_empty((n, 1) if with_entropy_grad else (0, 1))
        save_separate_ent_norm = with_entropy_grad and keep_mask is not None
        ent_maxima = log_prob.new_empty((n, 1) if save_separate_ent_norm else (0, 1))
        ent_denominators = log_prob.new_empty((n, 1) if save_separate_ent_norm else (0, 1))

        for start in range(0, n, step):
            end = min(start + step, n)
            z = _project_logits_chunk(
                hidden_states[start:end],
                weight,
                bias,
                output_dtype=output_dtype,
                temperature=temperature,
            )
            target_chunk = tokens[start:end]
            on_shard = (target_chunk >= vocab_start) & (target_chunk < vocab_end)
            local_target = (target_chunk - vocab_start).clamp(0, vocab_local - 1)
            rows = torch.arange(end - start, device=device)

            if keep_mask is None:
                z_max = z.max(dim=-1, keepdim=True).values
                _maybe_all_reduce(z_max, dist.ReduceOp.MAX, tp_group)
                norm_z = z - z_max if with_entropy else z.sub_(z_max)
                predicted = norm_z[rows, local_target].masked_fill_(~on_shard, 0.0).unsqueeze(-1)
                _maybe_all_reduce(predicted, dist.ReduceOp.SUM, tp_group)
                exp_z = norm_z.exp_()
                denom = exp_z.sum(dim=-1, keepdim=True)
                _maybe_all_reduce(denom, dist.ReduceOp.SUM, tp_group)
                log_prob[start:end] = predicted - denom.log()
                lp_maxima[start:end] = z_max
                lp_denominators[start:end] = denom
                if with_entropy:
                    p = exp_z.div_(denom)
                    sum_pz = (
                        torch.einsum("ij,ij->i", p, z).unsqueeze(-1)
                        if p.is_cuda
                        else (p * z).sum(dim=-1, keepdim=True)
                    )
                    _maybe_all_reduce(sum_pz, dist.ReduceOp.SUM, tp_group)
                    entropy[start:end] = (z_max + denom.log() - sum_pz).squeeze(-1)
                    if with_entropy_grad:
                        ent_sum_p_z[start:end] = sum_pz
                    del p, sum_pz
                del z, norm_z, exp_z, z_max, denom, predicted
            else:
                if with_entropy:
                    e_max = z.max(dim=-1, keepdim=True).values
                    _maybe_all_reduce(e_max, dist.ReduceOp.MAX, tp_group)
                    exp_e = (z - e_max).exp_()
                    e_denom = exp_e.sum(dim=-1, keepdim=True)
                    _maybe_all_reduce(e_denom, dist.ReduceOp.SUM, tp_group)
                    p_ent = exp_e.div_(e_denom)
                    sum_pz = (
                        torch.einsum("ij,ij->i", p_ent, z).unsqueeze(-1)
                        if p_ent.is_cuda
                        else (p_ent * z).sum(dim=-1, keepdim=True)
                    )
                    _maybe_all_reduce(sum_pz, dist.ReduceOp.SUM, tp_group)
                    entropy[start:end] = (e_max + e_denom.log() - sum_pz).squeeze(-1)
                    if with_entropy_grad:
                        ent_maxima[start:end] = e_max
                        ent_denominators[start:end] = e_denom
                        ent_sum_p_z[start:end] = sum_pz
                    del exp_e, p_ent, sum_pz, e_max, e_denom

                local_rows = torch.nonzero(on_shard, as_tuple=False).squeeze(-1)
                saved_targets = z[local_rows, local_target[local_rows]] if local_rows.numel() > 0 else None
                z.masked_fill_(~keep_mask[start:end], float("-inf"))
                if saved_targets is not None:
                    z[local_rows, local_target[local_rows]] = saved_targets
                z_max = z.max(dim=-1, keepdim=True).values
                _maybe_all_reduce(z_max, dist.ReduceOp.MAX, tp_group)
                z.sub_(z_max)
                predicted = z[rows, local_target].masked_fill_(~on_shard, 0.0).unsqueeze(-1)
                _maybe_all_reduce(predicted, dist.ReduceOp.SUM, tp_group)
                z.exp_()
                denom = z.sum(dim=-1, keepdim=True)
                _maybe_all_reduce(denom, dist.ReduceOp.SUM, tp_group)
                log_prob[start:end] = predicted - denom.log()
                lp_maxima[start:end] = z_max
                lp_denominators[start:end] = denom
                del z, z_max, denom, predicted, local_rows, saved_targets

        ctx.save_for_backward(
            hidden_states,
            weight,
            bias,
            tokens,
            keep_mask,
            lp_maxima,
            lp_denominators,
            ent_maxima,
            ent_denominators,
            ent_sum_p_z,
        )
        ctx.vocab_start = vocab_start
        ctx.with_entropy_grad = with_entropy_grad
        ctx.chunk_size = step
        ctx.temperature = temperature
        ctx.output_dtype = output_dtype
        if not with_entropy_grad:
            ctx.mark_non_differentiable(entropy)
        return log_prob, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_prob, grad_entropy):
        (
            hidden_states,
            weight,
            bias,
            tokens,
            keep_mask,
            lp_maxima,
            lp_denominators,
            ent_maxima,
            ent_denominators,
            ent_sum_p_z,
        ) = ctx.saved_tensors
        n = hidden_states.size(0)
        vocab_local = weight.size(0)
        vocab_start = ctx.vocab_start
        vocab_end = vocab_start + vocab_local
        need_dhidden = ctx.needs_input_grad[0]
        need_dweight = ctx.needs_input_grad[1]
        need_dbias = bias is not None and ctx.needs_input_grad[2]

        grad_hidden = torch.empty_like(hidden_states) if need_dhidden else None
        use_weight_main_grad = (
            need_dweight
            and getattr(weight, "main_grad", None) is not None
            and hasattr(weight, "grad_added_to_main_grad")
        )
        grad_weight_target = (
            weight.main_grad
            if use_weight_main_grad
            else (torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if need_dweight else None)
        )

        use_bias_main_grad = (
            need_dbias and getattr(bias, "main_grad", None) is not None and hasattr(bias, "grad_added_to_main_grad")
        )
        grad_bias_target = (
            bias.main_grad
            if use_bias_main_grad
            else (torch.zeros(bias.shape, device=bias.device, dtype=torch.float32) if need_dbias else None)
        )

        for start in range(0, n, ctx.chunk_size):
            end = min(start + ctx.chunk_size, n)
            h_chunk = hidden_states[start:end]
            z = _project_logits_chunk(
                h_chunk,
                weight,
                bias,
                output_dtype=ctx.output_dtype,
                temperature=ctx.temperature,
            )
            target_chunk = tokens[start:end]
            on_shard = (target_chunk >= vocab_start) & (target_chunk < vocab_end)
            local_rows = torch.nonzero(on_shard, as_tuple=False).squeeze(-1)
            local_target = target_chunk[local_rows] - vocab_start if local_rows.numel() > 0 else None
            g_lp = grad_log_prob[start:end].reshape(-1, 1).float()

            if keep_mask is None:
                if ctx.with_entropy_grad:
                    g_ent = grad_entropy[start:end].reshape(-1, 1).float()
                    p = (z - lp_maxima[start:end]).exp_().div_(lp_denominators[start:end])
                    grad_logits = z.neg_().add_(ent_sum_p_z[start:end]).mul_(g_ent).sub_(g_lp).mul_(p)
                    del p
                else:
                    grad_logits = z.sub_(lp_maxima[start:end]).exp_().div_(lp_denominators[start:end]).mul_(-g_lp)
                if local_target is not None:
                    grad_logits[local_rows, local_target] += g_lp[local_rows, 0]
            else:
                grad_ent_logits = None
                if ctx.with_entropy_grad:
                    g_ent = grad_entropy[start:end].reshape(-1, 1).float()
                    p_ent = (z - ent_maxima[start:end]).exp_().div_(ent_denominators[start:end])
                    grad_ent_logits = (ent_sum_p_z[start:end] - z).mul_(g_ent).mul_(p_ent)
                    del p_ent

                saved_targets = z[local_rows, local_target] if local_target is not None else None
                z.masked_fill_(~keep_mask[start:end], float("-inf"))
                if saved_targets is not None:
                    z[local_rows, local_target] = saved_targets
                grad_logits = z.sub_(lp_maxima[start:end]).exp_().div_(lp_denominators[start:end]).mul_(-g_lp)
                if local_target is not None:
                    grad_logits[local_rows, local_target] += g_lp[local_rows, 0]
                if grad_ent_logits is not None:
                    grad_logits.add_(grad_ent_logits)
                    del grad_ent_logits

            if ctx.temperature != 1.0:
                grad_logits.div_(ctx.temperature)

            grad_mm = grad_logits if grad_logits.dtype == weight.dtype else grad_logits.to(dtype=weight.dtype)

            if need_dbias:
                bias_grad_src = grad_logits if ctx.output_dtype == torch.float32 else grad_mm.float()
                grad_bias_target.add_(bias_grad_src.sum(dim=0).to(dtype=grad_bias_target.dtype))

            if need_dhidden:
                if grad_hidden.dtype == weight.dtype:
                    torch.mm(grad_mm, weight, out=grad_hidden[start:end])
                else:
                    grad_hidden[start:end] = torch.mm(grad_mm.float(), weight.float()).to(dtype=grad_hidden.dtype)

            if need_dweight:
                if (
                    grad_weight_target.dtype == torch.float32
                    and grad_mm.is_cuda
                    and grad_mm.dtype in (torch.bfloat16, torch.float16)
                    and h_chunk.dtype == grad_mm.dtype
                ):
                    torch.addmm(
                        grad_weight_target,
                        grad_mm.t(),
                        h_chunk,
                        out_dtype=torch.float32,
                        out=grad_weight_target,
                    )
                elif grad_weight_target.dtype == grad_mm.dtype == h_chunk.dtype:
                    grad_weight_target.addmm_(grad_mm.t(), h_chunk)
                else:
                    grad_weight_target.add_(
                        torch.mm(grad_mm.float().t(), h_chunk.float()).to(dtype=grad_weight_target.dtype)
                    )

            del grad_logits, grad_mm

        if use_weight_main_grad:
            weight.grad_added_to_main_grad = True
            grad_weight = torch.zeros_like(weight)
        elif need_dweight:
            grad_weight = grad_weight_target.to(dtype=weight.dtype)
        else:
            grad_weight = None

        if use_bias_main_grad:
            bias.grad_added_to_main_grad = True
            grad_bias = torch.zeros_like(bias)
        elif need_dbias:
            grad_bias = grad_bias_target.to(dtype=bias.dtype)
        else:
            grad_bias = None

        return grad_hidden, grad_weight, grad_bias, None, None, None, None, None, None, None, None


def calculate_linear_log_probs_and_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tokens: torch.Tensor,
    tp_group,
    *,
    with_entropy: bool = False,
    chunk_size: int = -1,
    log_prob_keep_mask: torch.Tensor | None = None,
    with_entropy_grad: bool = True,
    temperature: float = 1.0,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    hidden_states = hidden_states.contiguous()
    log_prob, entropy = _ChunkedLinearLogProbEntropy.apply(
        hidden_states,
        weight,
        bias,
        tokens,
        log_prob_keep_mask,
        tp_group,
        with_entropy,
        with_entropy_grad,
        chunk_size,
        temperature,
        output_dtype,
    )
    if hidden_states.size(0) == 0:
        log_prob = log_prob.squeeze(-1)
    if not with_entropy:
        entropy = None
    return log_prob, entropy
