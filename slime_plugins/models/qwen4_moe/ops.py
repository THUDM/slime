"""Qwen4 gated-residual (multi-stream hyper-connection) ops.

Matches transformers' Qwen4MoeTextGatedResidual:
  x_norm = group RMSNorm(x) with (1 + weight)
  mix    = sigmoid(up(silu(down(x_norm) / n)))
  input  = mean(mix * x_norm) over the n streams
  inject = 2 * sigmoid(gate(x_norm) / n)
  out    = x + y * inject              (per stream)
No residual mixing matrix; the streams stay independent.
"""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen4RMSNorm(nn.Module):
    """RMSNorm with (1 + weight), optionally grouped like HF Qwen4MoeTextRMSNorm."""

    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})")
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.group_size is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, self.group_size)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            xf = xf.flatten(-2)
        return (xf * (1.0 + self.weight.float())).type_as(x)


class Qwen4GatedResidual(nn.Module):
    """One Qwen4 hyper-connection branch (attn or mlp), or the final mixer."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        eps: float = 1e-6,
        use_combine: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        hc_hidden = hc_count * hidden_size
        self.hc_norm = Qwen4RMSNorm(hc_hidden, group_size=hidden_size, eps=eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, hc_hidden, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden, hc_count, bias=False) if use_combine else None

    def forward(self, hyper_input: torch.Tensor):
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(
                f"expected {self.hc_count * self.hidden_size} hyper-connection features, "
                f"got {hyper_input.shape[-1]}"
            )
        x = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(x) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (mix * x.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inject = 2.0 * torch.sigmoid(self.block_inject_weight(x) / self.hc_count)
        return mixed, hyper_input, inject
