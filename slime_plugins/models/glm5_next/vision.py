"""Checkpoint-compatible CogViT using the Transformers GLM-OCR building blocks."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.glm_ocr.modeling_glm_ocr import (
    GlmOcrVisionBlock,
    GlmOcrVisionMlp,
    GlmOcrVisionModel,
    GlmOcrVisionPatchEmbed,
    GlmOcrVisionPatchMerger,
)

from .attention import AscendRMSNorm, RMSNorm


class Glm5NextVisionBlock(GlmOcrVisionBlock):
    def __init__(self, config, *, ascend_parity=False):
        super().__init__(config)
        self.ascend_parity = ascend_parity
        norm = AscendRMSNorm if ascend_parity else RMSNorm
        self.norm1 = norm(config.hidden_size, config.rms_norm_eps)
        self.norm2 = norm(config.hidden_size, config.rms_norm_eps)
        if ascend_parity:
            from .ascend_vision import AscendVisionAttention

            self.attn = AscendVisionAttention(config)
        qk_eps = config.rms_norm_eps if ascend_parity else 1e-6
        self.attn.q_norm = norm(config.hidden_size // config.num_heads, qk_eps)
        self.attn.k_norm = norm(config.hidden_size // config.num_heads, qk_eps)
        self.mlp = Glm5NextVisionMLP(config, ascend_parity=ascend_parity)

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        attention = self.attn(
            self.norm1(hidden_states), cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kwargs
        )
        if self.ascend_parity:
            from sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops import (
                npu_add_rms_norm_batch_invariant,
            )

            normalized, _, residual = npu_add_rms_norm_batch_invariant(
                hidden_states, attention, self.norm2.weight, self.norm2.eps
            )
            return residual + self.mlp(normalized)
        # Match the fused residual-add/RMSNorm: normalize the FP32 sum,
        # while the residual branch itself is stored in the model dtype.
        residual = hidden_states.float() + attention.float()
        normalized = self.norm2(residual).to(hidden_states.dtype)
        return residual.to(hidden_states.dtype) + self.mlp(normalized)


class Glm5NextVisionMLP(GlmOcrVisionMlp):
    def __init__(self, config, *, ascend_parity=False):
        super().__init__(config, bias=True)
        self.limit = config.swiglu_limit
        self.ascend_parity = ascend_parity

    def forward(self, x):
        if self.ascend_parity:
            from .ascend_vision import packed_mlp

            return packed_mlp(self, x)
        gate = self.gate_proj(x).float().clamp(max=self.limit)
        up = self.up_proj(x).float().clamp(-self.limit, self.limit)
        return self.down_proj((F.silu(gate) * up).to(x.dtype))


class Glm5NextVisionMerger(GlmOcrVisionPatchMerger):
    def __init__(self, config, *, ascend_parity=False):
        super().__init__(config.out_hidden_size, config.projection_intermediate_size, config.hidden_act)
        self.limit = config.swiglu_limit
        self.ascend_parity = ascend_parity

    def forward(self, x):
        x = self.proj(x)
        if self.ascend_parity:
            norm = self.post_projection_norm
            x = F.layer_norm(x.float(), norm.normalized_shape, norm.weight.float(), norm.bias.float(), 1e-6).to(
                x.dtype
            )
        else:
            x = self.post_projection_norm(x)
        x = self.act1(x)
        if self.ascend_parity:
            from .ascend_vision import packed_mlp

            return packed_mlp(self, x)
        gate = self.gate_proj(x).float().clamp(max=self.limit)
        up = self.up_proj(x).float().clamp(-self.limit, self.limit)
        return self.down_proj((F.silu(gate) * up).to(x.dtype))


class Glm5NextPatchEmbed(GlmOcrVisionPatchEmbed):
    def forward(self, hidden_states):
        # Every input is exactly one non-overlapping Conv3d patch. GEMM
        # implements the same contraction without cuDNN's BF16 Conv3d fallback.
        patches = hidden_states.reshape(-1, self.proj.weight[0].numel()).to(self.proj.weight.dtype)
        # SGLang's Conv3dLayer uses this same GEMM and fused bias epilogue.
        return F.linear(patches, self.proj.weight.flatten(1), self.proj.bias)


class Glm5NextVisionModel(GlmOcrVisionModel):
    def __init__(self, config, *, ascend_parity=False):
        super().__init__(config)
        self.patch_embed = Glm5NextPatchEmbed(config)
        self.ascend_parity = ascend_parity
        self.merger = Glm5NextVisionMerger(config, ascend_parity=ascend_parity)
        self.blocks = nn.ModuleList(
            [Glm5NextVisionBlock(config, ascend_parity=ascend_parity) for _ in range(config.depth)]
        )
        norm = AscendRMSNorm if ascend_parity else RMSNorm
        self.post_layernorm = norm(config.hidden_size, config.rms_norm_eps)
        if ascend_parity:
            from .ascend_vision import AscendVisionRoPE

            self.rotary_pos_emb = AscendVisionRoPE(config)

    def forward(self, hidden_states, grid_thw, **kwargs):
        if not self.ascend_parity or len(grid_thw) <= 1:
            return super().forward(hidden_states, grid_thw, **kwargs)
        # Keep projection shapes independent of packed prompt order.
        counts = grid_thw.prod(dim=-1).tolist()
        outputs = [
            super(Glm5NextVisionModel, self).forward(pixels, grid_thw[i : i + 1], **kwargs)
            for i, pixels in enumerate(hidden_states.split(counts))
        ]
        return BaseModelOutputWithPooling(
            last_hidden_state=torch.cat([x.last_hidden_state for x in outputs]),
            pooler_output=torch.cat([x.pooler_output for x in outputs]),
        )

    def _apply(self, fn, recurse=True):
        # Frequencies are not checkpoint parameters. Preserve their original
        # FP32 values when Megatron casts the model weights to BF16.
        inv_freq = self.rotary_pos_emb.inv_freq
        super()._apply(fn, recurse=recurse)
        self.rotary_pos_emb.inv_freq = inv_freq.to(device=self.rotary_pos_emb.inv_freq.device)
        return self
