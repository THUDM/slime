import re
from functools import lru_cache

import torch

from transformers import AutoConfig

from ..hf_to_megatron.common import strip_mcore_wrappers


@lru_cache(maxsize=4)
def _text_config(path):
    return AutoConfig.from_pretrained(path).text_config


def _split_qkv(args, param):
    """Inverse of hf_to_megatron.qwen4_moe._merge_qkv."""
    num_groups = args.num_query_groups
    num_heads = args.num_attention_heads
    head_dim = args.kv_channels or (args.hidden_size // num_heads)
    queries_per_group = num_heads // num_groups
    hidden = args.hidden_size

    groups = param.view(num_groups, -1, hidden)
    q_rows = 2 * queries_per_group * head_dim
    q = (
        groups[:, :q_rows]
        .reshape(num_groups, 2, queries_per_group, head_dim, hidden)
        .transpose(1, 2)
        .reshape(-1, hidden)
    )
    k = groups[:, q_rows : q_rows + head_dim].reshape(-1, hidden)
    v = groups[:, q_rows + head_dim : q_rows + 2 * head_dim].reshape(-1, hidden)
    return q.contiguous(), k.contiguous(), v.contiguous()


def convert_qwen4_moe_to_hf(args, name, param):
    """Convert Qwen4 MoE parameters from Megatron to HuggingFace names.

    Mirrors hf_to_megatron.qwen4_moe.qwen4_moe_hf_tensor. The PLE n-gram table
    is intentionally not synced: it is frozen during RL and SGLang keeps the
    table it loaded from the initial HF checkpoint (41 GiB otherwise).
    """
    name = strip_mcore_wrappers(name)

    if name == "embedding.word_embeddings.weight":
        return [("model.language_model.embed_tokens.weight", param)]
    if name == "output_layer.weight":
        return [("lm_head.weight", param)]
    if name == "decoder.final_layernorm.weight":
        return [("model.language_model.norm.weight", param)]

    layer_match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
    if not layer_match:
        raise ValueError(f"Unknown Qwen4 parameter name: {name}")
    layer_idx, rest = layer_match.groups()
    prefix = f"model.language_model.layers.{layer_idx}"

    # Hyper-connections and the global final mixer.
    if rest.startswith(("attn_hyper_connection.", "mlp_hyper_connection.")):
        return [(f"{prefix}.{rest}", param)]
    if rest.startswith("hyper_connection_mixer."):
        return [(f"model.language_model.{rest}", param)]

    # PLE / engram. The 41 GiB n-gram table is frozen and stays as SGLang
    # loaded it; the small PLE projections still sync normally.
    if rest.startswith("ple."):
        if rest.endswith("ngram_embedding.weight"):
            return []
        return [(f"{prefix}.{rest}", param)]

    # GDN layers (mcore CP-capable GatedDeltaNet).
    if rest == "self_attention.in_proj.weight":
        text = _text_config(args.hf_checkpoint)
        qk = text.linear_num_key_heads * text.linear_key_head_dim
        v = text.linear_num_value_heads * text.linear_value_head_dim
        heads = text.linear_num_value_heads
        q, k, val, z, beta, alpha = param.split([qk, qk, v, v, heads, heads], dim=0)
        return [
            (f"{prefix}.linear_attn.in_proj_qkv.weight", torch.cat((q, k, val), dim=0)),
            (f"{prefix}.linear_attn.in_proj_z.weight", z),
            (f"{prefix}.linear_attn.in_proj_b.weight", beta),
            (f"{prefix}.linear_attn.in_proj_a.weight", alpha),
        ]
    gdn_direct = {
        "self_attention.conv1d.weight": "linear_attn.conv1d.weight",
        "self_attention.dt_bias": "linear_attn.dt_bias",
        "self_attention.A_log": "linear_attn.A_log",
        "self_attention.out_norm.weight": "linear_attn.norm.weight",
        "self_attention.out_proj.weight": "linear_attn.out_proj.weight",
    }
    if rest in gdn_direct:
        return [(f"{prefix}.{gdn_direct[rest]}", param)]

    # Legacy HF-style GDN module (kept for compatibility).
    if rest.startswith("self_attention.linear_attn."):
        suffix = rest.removeprefix("self_attention.")
        return [(f"{prefix}.{suffix}", param)]

    # Dense (QSA) attention layers.
    if rest.startswith("self_attention.indexer."):
        suffix = rest.removeprefix("self_attention.")
        return [(f"{prefix}.self_attn.{suffix}", param)]
    if rest == "self_attention.linear_proj.weight":
        return [(f"{prefix}.self_attn.o_proj.weight", param)]
    if rest == "self_attention.linear_qkv.weight":
        q, k, v = _split_qkv(args, param)
        return [
            (f"{prefix}.self_attn.q_proj.weight", q),
            (f"{prefix}.self_attn.k_proj.weight", k),
            (f"{prefix}.self_attn.v_proj.weight", v),
        ]
    if rest == "self_attention.q_layernorm.weight":
        return [(f"{prefix}.self_attn.q_norm.weight", param)]
    if rest == "self_attention.k_layernorm.weight":
        return [(f"{prefix}.self_attn.k_norm.weight", param)]

    # MoE.
    if rest == "mlp.router.weight":
        return [(f"{prefix}.mlp.gate.weight", param)]

    # TEGroupedMLP keeps one parameter per expert; SGLang maps the per-expert
    # names back into its fused gate_up_proj/down_proj buffers.
    expert_match = re.fullmatch(r"mlp\.experts\.linear_fc([12])\.weight(\d+)", rest)
    if expert_match:
        projection, expert_idx = expert_match.groups()
        if projection == "1":
            gate, up = param.chunk(2, dim=0)
            return [
                (f"{prefix}.mlp.experts.{expert_idx}.gate_proj.weight", gate),
                (f"{prefix}.mlp.experts.{expert_idx}.up_proj.weight", up),
            ]
        return [(f"{prefix}.mlp.experts.{expert_idx}.down_proj.weight", param)]

    if rest in {"mlp.experts.linear_fc1", "mlp.experts.linear_fc1.weight"}:
        return [(f"{prefix}.mlp.experts.gate_up_proj", param)]
    if rest in {"mlp.experts.linear_fc2", "mlp.experts.linear_fc2.weight"}:
        return [(f"{prefix}.mlp.experts.down_proj", param)]

    if rest == "mlp.shared_experts.linear_fc1.weight":
        gate, up = param.chunk(2, dim=0)
        return [
            (f"{prefix}.mlp.shared_expert.gate_proj.weight", gate),
            (f"{prefix}.mlp.shared_expert.up_proj.weight", up),
        ]
    if rest == "mlp.shared_experts.linear_fc2.weight":
        return [(f"{prefix}.mlp.shared_expert.down_proj.weight", param)]
    if rest == "mlp.shared_experts.gate_weight":
        return [(f"{prefix}.mlp.shared_expert_gate.weight", param)]

    raise ValueError(f"Unknown Qwen4 parameter name: {name}")
