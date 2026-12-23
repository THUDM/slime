"""Value and gradient boundaries for the GLM-5.3 Ascend actor."""

from itertools import pairwise

import torch


class _ServingValue(torch.autograd.Function):
    """Use the rollout value and the derivative of the differentiable training op."""

    @staticmethod
    def forward(ctx, training, serving):
        if training.shape != serving.shape or training.dtype != serving.dtype or training.device != serving.device:
            raise ValueError("Training and serving tensors must have matching shape, dtype and device")
        return serving

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def serving_value(training, serving):
    return _ServingValue.apply(training, serving.detach())


def replay_value(cache, key, signature, compute):
    """Share a detached value only across one layer's reentrant checkpoint."""
    replay = torch.is_grad_enabled()
    if replay and cache is not None and key in cache:
        saved_signature, value = cache.pop(key)
        if saved_signature != signature:
            raise ValueError(f"Packed input changed during {key} recomputation")
        return value
    with torch.no_grad():
        value = compute()
        if cache is not None and not replay:
            # Serving kernels may overwrite their inputs, in particular gated RMSNorm.
            cache[key] = signature, value.detach().clone()
        return value


def packed_boundaries(packed, tokens):
    lengths = getattr(packed, "cu_seqlens_q_cpu", None)
    if lengths is None:
        lengths = packed if isinstance(packed, torch.Tensor) else packed.cu_seqlens_q
    bounds = tuple(lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths)
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != tokens or any(a > b for a, b in pairwise(bounds)):
        raise ValueError("Packed offsets must cover the complete token stream in order")
    return bounds


def prompt_mask(input_ids, packed, prompts):
    """Exclude generated copies of visual placeholder IDs and packed padding."""
    bounds = packed_boundaries(packed, input_ids.numel())
    if len(prompts) >= len(bounds):
        raise ValueError("Missing packed prompt offsets")
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for length, start, end in zip(prompts, bounds, bounds[1:], strict=False):
        if not 0 <= length <= end - start:
            raise ValueError("Prompt length exceeds its packed sequence")
        mask[start : start + length] = True
    return mask


def final_mean(streams):
    from sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops import npu_mean_batch_invariant

    with torch.no_grad():
        serving = npu_mean_batch_invariant(streams, [-2]).to(streams.dtype)
    if torch.is_grad_enabled() and streams.requires_grad:
        return serving_value(streams.float().mean(-2).to(streams.dtype), serving)
    return serving


def selected_logprobs(training, logits, targets, keep_mask, chunk_size):
    """Score the sampled tokens using the rollout FP32 log-softmax, without replacing the entropy graph."""
    from sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops import (
        npu_log_softmax_batch_invariant,
    )

    if not logits.numel():
        return training
    size = chunk_size if chunk_size > 0 else logits.shape[0]
    scores = []
    with torch.no_grad():
        for start in range(0, logits.shape[0], size):
            rows = slice(start, start + size)
            token = targets[rows].reshape(-1, 1)
            x = logits[rows].float()
            if keep_mask is not None:
                # Always retain the sampled token, as in the native top-p loss.
                allowed = x.masked_fill(~keep_mask[rows], -torch.inf)
                allowed.scatter_(1, token, x.gather(1, token))
                x = allowed
            probs = npu_log_softmax_batch_invariant(x, dim=-1, _half_to_float=False)
            scores.append(probs.gather(1, token))
    return serving_value(training, torch.cat(scores).reshape_as(training))
