"""Ascend CogViT forward boundaries for the GLM-5.3 multimodal actor."""

from itertools import pairwise

import torch
import torch.nn.functional as F
from transformers.models.glm_ocr.modeling_glm_ocr import (
    GlmOcrVisionAttention,
    GlmOcrVisionRotaryEmbedding,
    apply_rotary_pos_emb_vision,
)

from .parity import packed_boundaries, serving_value


def packed_mlp(layer, x):
    # Preserve the two checkpoint keys but project and round as a single BF16 GEMM.
    gate, up = layer.gate_proj, layer.up_proj
    weight = torch.cat((gate.weight, up.weight))
    bias = torch.cat((gate.bias, up.bias)) if gate.bias is not None else None
    gate, up = F.linear(x, weight, bias).chunk(2, dim=-1)
    return layer.down_proj(F.silu(gate.clamp(max=layer.limit)) * up.clamp(-layer.limit, layer.limit))


class AscendVisionRoPE(GlmOcrVisionRotaryEmbedding):
    """Use the serving RoPE table for the BF16 NPU training forward."""

    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("_serving_cache", None, persistent=False)

    def _apply(self, fn, recurse=True):
        self._serving_cache = None
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def forward(self, x, position_ids):
        if self._serving_cache is None:
            from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

            # Match Glm5NextVisionModel in SGLang: compute the full FP32
            # table on the target NPU, then round to the activation dtype.
            # A private buffer avoids sharing state with another model.
            head_dim = x.shape[-1] // self.config.num_heads
            with torch.device(x.device):
                rope = RotaryEmbedding(
                    head_size=head_dim,
                    rotary_dim=head_dim // 2,
                    max_position_embeddings=8192,
                    base=10000.0,
                    is_neox_style=True,
                    dtype=x.dtype,
                )
            self._serving_cache = rope.cos_sin_cache.to(x.dtype)

        cos, sin = self._serving_cache[position_ids.to(x.device)].chunk(2, dim=-1)
        return self.recomposition_frequencies(cos), self.recomposition_frequencies(sin)


class AscendVisionAttention(GlmOcrVisionAttention):
    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        from sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops import (
            npu_fused_infer_attention_score_batch_invariant,
        )

        length = hidden_states.shape[0]
        bounds = packed_boundaries(cu_seqlens, length)
        spans = [(a, b) for a, b in pairwise(bounds) if b > a]
        if not spans or (self.training and self.attention_dropout):
            raise ValueError("Ascend vision parity requires nonempty inputs and zero attention dropout")
        ends = tuple(b for _, b in spans)
        q, k, v = self.qkv(hidden_states).reshape(length, 3, self.num_heads, -1).unbind(1)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(self.q_norm(q), self.k_norm(k), cos.to(q.dtype), sin.to(q.dtype))
        with torch.no_grad():
            output = npu_fused_infer_attention_score_batch_invariant(
                query=q.contiguous(),
                key=k.contiguous(),
                value=v.contiguous(),
                actual_seq_lengths=ends,
                actual_seq_lengths_kv=ends,
                scale=self.scaling,
                num_heads=self.num_heads,
                num_key_value_heads=self.num_heads,
                sparse_mode=0,
                input_layout="TND",
            )[0]
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            # FIA has no backward. Only a trainable tower needs the SDPA graph.
            pieces = []
            for a, b in spans:
                inputs = (t[a:b].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
                pieces.append(F.scaled_dot_product_attention(*inputs, scale=self.scaling)[0].transpose(0, 1))
            output = serving_value(torch.cat(pieces), output)
        return self.proj(output.reshape(length, -1).contiguous())
