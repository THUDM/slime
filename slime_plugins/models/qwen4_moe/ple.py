"""Qwen4 PLE (Per-Layer Embedding / engram) module.

Mirrors transformers' Qwen4MoeTextPLELayer:
  - hashed bigram/trigram ids -> 16 n-gram heads, each with its own prime vocab
  - one shared ~20B embedding table (padded)
  - key/value projections, gate by the 4 residual streams, dilated depthwise conv
The shared ~20B table stays on CPU, is frozen, and is excluded from Megatron
checkpoints and reloaded from the initial HF checkpoint on resume.
"""

from __future__ import annotations


import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import Qwen4RMSNorm

_CURRENT_INPUT_IDS = None


def set_current_input_ids(input_ids):
    """Called by the GPTModel forward wrapper; consumed by the PLE layer."""
    global _CURRENT_INPUT_IDS
    _CURRENT_INPUT_IDS = input_ids


def get_current_input_ids():
    return _CURRENT_INPUT_IDS


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class Qwen4NGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim: int, layer_idx: int, ple_layer_index: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.head_dim_per_ngram = head_dim_per_ngram
        self.seed = config.seed
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id

        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size

        self.register_buffer(
            "layer_multipliers",
            _build_layer_multipliers(self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed),
        )
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(self.head_vocab_sizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(self.head_offsets, dtype=torch.long))
        padded = math.ceil(self.total_vocab_size / config.make_ngram_vocab_size_divisible_by) * (
            config.make_ngram_vocab_size_divisible_by
        )
        self.padded_vocab_size = padded
        dtype = getattr(config, "dtype", None)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.ngram_embedding = nn.Embedding(padded, head_dim_per_ngram, dtype=dtype or torch.float32, device="cpu")
        # Frozen lookup table: keep it on CPU (host memory) and out of the optimizer.
        self.ngram_embedding.weight.requires_grad_(False)
        # The 41 GiB frozen table is excluded from Megatron checkpoints; reload it
        # from --hf-checkpoint when resuming instead of serializing it every save.
        self.ngram_embedding.weight._slime_reload_from_hf = True

    def _apply(self, _fn, _recurse=True):
        # The ~20B n-gram table must not follow model.to(...)/.cuda(); it stays on
        # CPU and is gathered row-wise in forward.
        return self

    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        """1-D helper: shift right within a segment, resetting after EOS."""
        if shift == 0:
            return token_ids
        length = token_ids.shape[0]
        positions = torch.arange(length, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=0).values
        previous_eos = torch.cat(
            [torch.full((1,), -1, dtype=torch.long, device=token_ids.device), previous_eos_inclusive[:-1]]
        )
        segment_start = previous_eos + 1
        position_in_segment = positions - segment_start
        source_positions = positions - shift
        shifted = token_ids.gather(0, source_positions.clamp_min(0))
        valid = (position_in_segment >= shift) & (source_positions >= 0)
        return torch.where(valid, shifted, torch.full_like(token_ids, self.eos_token_id))

    def _forward_1d(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.shape[0]
        device = input_ids.device
        multipliers = self.layer_multipliers.to(device)
        previous = input_ids.new_full((self.context_len,), self.eos_token_id)
        history = torch.cat([previous, input_ids], dim=0)
        shifted = [self._shift_right_ignore_eos(history, shift) for shift in range(self.ngram_size)]

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * multipliers[0]
            for position in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[position] * multipliers[position])
            sizes = self.ngram_heads_vocab_sizes[start:end].to(device)
            offsets = self.ngram_heads_offsets[start:end].to(device)
            ngram_ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            blocks.append(ngram_ids)
        ngram_ids = torch.cat(blocks, dim=-1)[-length:]
        table = self.ngram_embedding.weight
        emb = self.ngram_embedding(ngram_ids.to(table.device))
        return emb.to(device).flatten(-2)

    def forward(self, input_ids: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids: [B, S] (packed sequences use B=1 with cu_seqlens)."""
        if cu_seqlens is not None:
            if input_ids.shape[0] != 1:
                raise ValueError("packed PLE expects batch size 1")
            flat = input_ids[0]
            pieces = [
                self._forward_1d(flat[start:end])
                for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True)
            ]
            return torch.cat(pieces, dim=0).unsqueeze(0)
        return torch.stack([self._forward_1d(row) for row in input_ids], dim=0)


class Qwen4PLELayer(nn.Module):
    def __init__(self, config, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.ple_embed_dim = config.ple_embed_dim
        hc_hidden = self.hidden_size * self.hc_count
        conv_kernel = config.ple_conv_kernel_size
        self.conv_dilation = config.ngram_size

        self.ple_embedding = Qwen4NGramEmbedding(config, self.ple_embed_dim, layer_idx, ple_layer_index)
        self.key_proj = nn.Linear(self.ple_embed_dim, hc_hidden, bias=False)
        self.value_proj = nn.Linear(self.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4RMSNorm(hc_hidden, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_hidden,
            hc_hidden,
            kernel_size=conv_kernel,
            groups=hc_hidden,
            dilation=self.conv_dilation,
            bias=False,
        )

    def _short_conv(self, x: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        """Causal depthwise conv per packed sequence, then SiLU."""
        bias = self.conv1d.bias
        if bias is not None:
            raise NotImplementedError("Qwen4 PLE conv is bias-free")
        weight = self.conv1d.weight.squeeze(1).unsqueeze(1)  # [C, 1, k]
        dilation = self.conv1d.dilation[0]
        pad = (self.conv1d.kernel_size[0] - 1) * dilation
        channels = x.shape[-1]

        def one(segment: torch.Tensor) -> torch.Tensor:
            # segment: [L, C]
            seg = segment.transpose(0, 1).unsqueeze(0)  # [1, C, L]
            y = F.conv1d(F.pad(seg, (pad, 0)), weight, dilation=dilation, groups=channels)
            y = y[..., : seg.shape[-1]]
            return F.silu(y).squeeze(0).transpose(0, 1)

        if cu_seqlens is not None:
            if x.shape[0] != 1:
                raise ValueError("packed PLE expects batch size 1")
            flat = x[0]
            pieces = [
                one(flat[start:end])
                for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True)
            ]
            return torch.cat(pieces, dim=0).unsqueeze(0)
        return torch.stack([one(row) for row in x], dim=0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = self.hc_count
        hidden_size = self.hidden_size
        embeddings = self.ple_embedding(input_ids, cu_seqlens)

        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (n, hidden_size))
        value = self.value_proj(embeddings)
        query = self.norm_query(hidden_states).unflatten(-1, (n, hidden_size))

        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)  # [B, S, n, H]
        gated_flat = gated.flatten(-2)
        gated_normed = self.norm_conv(gated_flat)
        return gated_flat + self._short_conv(gated_normed, cu_seqlens)

    def forward_segment(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        drop: int,
    ) -> torch.Tensor:
        """Single segment with pre-gathered halo (CP path).

        ``input_ids`` starts ``drop`` tokens before ``hidden_states`` so the
        n-gram window of the first hidden row is complete. The extra leading
        embedding rows are dropped before gating; the conv then consumes the
        halo rows of ``hidden_states`` as its causal history.
        """
        n = self.hc_count
        hidden_size = self.hidden_size
        embeddings = self.ple_embedding(input_ids, None)
        if drop:
            embeddings = embeddings[:, drop:]
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (n, hidden_size))
        value = self.value_proj(embeddings)
        query = self.norm_query(hidden_states).unflatten(-1, (n, hidden_size))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_flat = gated.flatten(-2)
        gated_normed = self.norm_conv(gated_flat)
        return gated_flat + self._short_conv(gated_normed, None)
