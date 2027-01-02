# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
# Adapted from verl's TRIAGE implementation for packed responses and slime step normalization.
"""TRIAGE (arXiv:2610.07043) stabilizes training when learner and sampler log probabilities differ."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.distributed as dist

Responses = torch.Tensor | Sequence[torch.Tensor]

TRIAGE_ARG_HELP = {
    "gate_segment_size": "Number of response positions per Gate segment.",
    "gate_mean_gap_threshold": "Down-weight negative-gap tokens when the segment mean gap falls below this value.",
    "gate_mean_gap_weight": "Weight for negative-gap tokens in segments below the mean-gap threshold.",
    "gate_severe_gap_threshold": "Apply the severe weight below this segment mean gap.",
    "gate_severe_weight": "Minimum Gate weight before per-response normalization.",
    "gate_tail_gap_threshold": "Count tokens with gaps below this threshold as tail tokens.",
    "gate_tail_count": "Tail tokens per segment needed to reach the severe weight.",
    "repair_segment_size": "Number of response positions per Repair segment.",
    "repair_gap_threshold": "Penalize positive-advantage segments with a mean gap below this threshold.",
    "repair_huber_beta": "Positive scale of the one-sided pseudo-Huber penalty.",
    "repair_coef": "Weight of the mean Repair penalty. Set to zero for Gate only.",
}


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


@dataclass
class TriageConfig:
    gate_segment_size: int = 64
    gate_mean_gap_threshold: float = -0.15
    gate_mean_gap_weight: float = 0.3
    gate_severe_gap_threshold: float = -0.45
    gate_severe_weight: float = 0.1
    gate_tail_gap_threshold: float = -1.5
    gate_tail_count: int = 2
    repair_segment_size: int = 128
    repair_gap_threshold: float = -0.03
    repair_huber_beta: float = 0.022360679775
    repair_coef: float = 0.015

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int:
                _positive_int(field.name, value)
            elif isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number.")
        if not self.gate_severe_gap_threshold <= self.gate_mean_gap_threshold <= 0:
            raise ValueError("Expected gate_severe_gap_threshold <= gate_mean_gap_threshold <= 0.")
        if self.gate_tail_gap_threshold > 0:
            raise ValueError("gate_tail_gap_threshold must be nonpositive.")
        if not 1e-8 <= self.gate_severe_weight <= self.gate_mean_gap_weight <= 1:
            raise ValueError("Expected 1e-8 <= gate_severe_weight <= gate_mean_gap_weight <= 1.")
        if self.repair_gap_threshold > 0:
            raise ValueError("repair_gap_threshold must be nonpositive.")
        if self.repair_huber_beta <= 0:
            raise ValueError("repair_huber_beta must be positive.")
        if self.repair_coef < 0:
            raise ValueError("repair_coef must be nonnegative.")

    @classmethod
    def from_args(cls, args) -> "TriageConfig":
        return cls(**{f.name: getattr(args, f"triage_{f.name}", f.default) for f in fields(cls)})

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TriageConfig":
        unknown = data.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown TRIAGE parameters: {unknown}")
        return cls(**data)


def validate_triage_args(args) -> None:
    if not getattr(args, "use_triage", False):
        return

    from slime.utils.ppo_utils import get_pg_loss_type

    TriageConfig.from_args(args)
    if getattr(args, "loss_type", "policy_loss") != "policy_loss":
        raise ValueError("--use-triage requires --loss-type policy_loss.")
    if getattr(args, "use_score_centering", False):
        raise ValueError("--use-triage cannot combine with --use-score-centering.")
    if get_pg_loss_type(args) != "ppo":
        raise ValueError("--use-triage requires --pg-loss-type ppo.")


def _flatten(values: Responses) -> tuple[torch.Tensor, list[int]]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 2:
            raise ValueError("Expected a padded [batch, tokens] tensor.")
        return values.flatten(), [values.size(1)] * values.size(0)
    if not isinstance(values, Sequence) or any(not isinstance(x, torch.Tensor) or x.ndim != 1 for x in values):
        raise ValueError("Expected a packed sequence of 1D tensors.")
    flat = torch.cat(list(values)) if values else torch.empty(0)
    return flat, [x.numel() for x in values]


class _Segments:
    """Assign disjoint segment ranges to responses without padding to the longest row."""

    def __init__(self, mask: torch.Tensor, lengths: list[int], segment_size: int):
        self.lengths = lengths
        self.active = mask > 0
        sizes = [(length + segment_size - 1) // segment_size for length in lengths]
        self.size = sum(sizes)
        row_sizes, segment_counts = torch.tensor([lengths, sizes], dtype=torch.long, device=mask.device)
        offsets = segment_counts.cumsum(0) - segment_counts
        self.rows = torch.repeat_interleave(row_sizes, output_size=mask.numel())

        # Global token positions retain internal mask gaps. Empty rows never contribute.
        positions = torch.arange(mask.numel(), device=mask.device)
        first = positions.new_full((len(self.lengths),), mask.numel())
        first.scatter_reduce_(0, self.rows, torch.where(self.active, positions, mask.numel()), reduce="amin")
        self.ids = offsets[self.rows] + (positions - first[self.rows]).clamp_min(0) // segment_size

    def segment_sum(self, values):
        return values.new_zeros(self.size).scatter_add_(0, self.ids, values)

    def response_sum(self, values):
        # Scattering thousands of small fp32 weights into one accumulator can
        # noticeably change a long response's mass. Use a reduction per row.
        if not self.lengths:
            return values.new_empty(0)
        return torch.stack([row.sum() for row in values.split(self.lengths)])


def count_triage_segments(response_mask: Responses, segment_size: int) -> torch.Tensor:
    """Count segments containing at least one valid token."""
    _positive_int("segment_size", segment_size)
    mask, lengths = _flatten(response_mask)
    segments = _Segments(mask, lengths, segment_size)
    return (segments.segment_sum(segments.active.long()) > 0).sum()


def _segment_stats(delta, advantages, response_mask, segment_size):
    padded = isinstance(delta, torch.Tensor)
    if any(isinstance(x, torch.Tensor) != padded for x in (advantages, response_mask)):
        raise ValueError("TRIAGE inputs must use the same padded or packed representation.")
    if padded and not delta.shape == advantages.shape == response_mask.shape:
        raise ValueError("TRIAGE inputs must have matching shapes.")
    mask, mask_lengths = _flatten(response_mask)
    gap, lengths = _flatten(delta)
    advantage, adv_lengths = _flatten(advantages)
    if lengths != mask_lengths or lengths != adv_lengths:
        raise ValueError("TRIAGE inputs must have matching batch lengths and token shapes.")

    segments = _Segments(mask, lengths, segment_size)
    active = segments.active
    dtype = torch.float64 if gap.dtype == torch.float64 else torch.float32
    if gap.numel() == 0:
        # Keep zero gradients connected for empty differentiable inputs.
        gap = gap.to(dtype) + advantage.to(dtype) + mask.to(dtype)
    gap = torch.where(active, gap.to(dtype), 0.0)
    advantage = torch.where(active, advantage.detach().to(dtype), 0.0)
    counts = segments.segment_sum(active.to(dtype))
    mean_gap = segments.segment_sum(gap) / counts.clamp_min(1)
    return segments, gap, mean_gap, segments.segment_sum(advantage)


@torch.no_grad()
def compute_triage_gate_weights(
    delta: Responses, advantages: Responses, response_mask: Responses, config: TriageConfig
):
    """Return detached, mass-preserving weights and the pre-normalization Gate decisions."""
    segments, gap, mean_gap, advantage_sum = _segment_stats(delta, advantages, response_mask, config.gate_segment_size)
    active = segments.active
    mean_weight = torch.ones_like(mean_gap)
    mean_weight.masked_fill_(mean_gap < config.gate_mean_gap_threshold, config.gate_mean_gap_weight)
    mean_weight.masked_fill_(mean_gap < config.gate_severe_gap_threshold, config.gate_severe_weight)
    tail = active & (gap < config.gate_tail_gap_threshold)
    tail_count = segments.segment_sum(tail.to(gap.dtype))
    tail_fraction = (tail_count / config.gate_tail_count).clamp(max=1.0)
    # Preserve even tiny severe weights at saturation in fp32.
    tail_weight = (1.0 - tail_fraction) + config.gate_severe_weight * tail_fraction
    segment_weight = torch.where(advantage_sum < 0, torch.minimum(mean_weight, tail_weight), 1.0)
    raw = torch.where(active & (gap < 0), segment_weight[segments.ids], 1.0)

    mass = segments.response_sum(torch.where(active, raw, 0.0))
    scale = segments.response_sum(active.to(gap.dtype)) / mass.clamp_min(config.gate_severe_weight)
    weights = torch.where(active, raw * scale[segments.rows], 1.0)
    gated = raw < 1.0
    if isinstance(delta, torch.Tensor):
        return weights.view_as(delta), gated.view_as(delta)
    return list(weights.split(segments.lengths)), list(gated.split(segments.lengths))


def compute_triage_repair_penalty(
    delta: Responses, advantages: Responses, response_mask: Responses, config: TriageConfig
) -> torch.Tensor:
    """Sum one-sided pseudo-Huber penalties before optimizer-step normalization."""
    _, _, mean_gap, advantage_sum = _segment_stats(delta, advantages, response_mask, config.repair_segment_size)
    beta = config.repair_huber_beta
    violation = torch.relu(config.repair_gap_threshold - mean_gap)
    penalty = beta**2 * (torch.sqrt(1.0 + (violation / beta).square()) - 1.0)
    return (penalty * (advantage_sum > 0)).sum()


def compute_triage_step_metadata(
    loss_masks: Sequence[torch.Tensor],
    config: TriageConfig,
    *,
    calculate_per_token_loss: bool,
    step_global_batch_size: int,
    dp_group=None,
    dp_size: int = 1,
    device: torch.device | None = None,
) -> dict[str, int | float]:
    """Reduce over DP only. Each CP rank already holds the full response masks."""
    if config.repair_coef == 0:
        return {}
    # Empty ranks must still join the collective on the process group's device.
    target_device = device if device is not None else (loss_masks[0].device if loss_masks else torch.device("cpu"))
    counts = torch.zeros(2, dtype=torch.float64, device=target_device)
    if loss_masks:
        counts[0] = count_triage_segments(loss_masks, config.repair_segment_size)
        if calculate_per_token_loss:
            counts[1] = sum(m.sum(dtype=torch.float64).clamp_min(1) for m in loss_masks)
    if dp_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=dp_group)
    num_segments, num_tokens = counts.tolist()
    return {
        "triage_num_repair_segments": int(num_segments),
        "triage_step_loss_denom": float(num_tokens if calculate_per_token_loss else step_global_batch_size),
    }
