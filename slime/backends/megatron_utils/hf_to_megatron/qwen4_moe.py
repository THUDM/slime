from __future__ import annotations

import re

import torch

from .common import SafetensorReader, strip_mcore_wrappers


def _merge_qkv(reader: SafetensorReader, prefix: str, text_config, suffix: str) -> torch.Tensor:
    q = reader.get_tensor(f"{prefix}.q_proj.{suffix}")
    k = reader.get_tensor(f"{prefix}.k_proj.{suffix}")
    v = reader.get_tensor(f"{prefix}.v_proj.{suffix}")
    num_groups = text_config.num_key_value_heads
    queries_per_group = text_config.num_attention_heads // num_groups
    head_dim = text_config.head_dim

    trailing_shape = q.shape[1:]
    q = q.reshape(num_groups, queries_per_group, 2, head_dim, *trailing_shape).transpose(1, 2)
    q = q.flatten(1, 3)
    k = k.reshape(num_groups, head_dim, *trailing_shape)
    v = v.reshape(num_groups, head_dim, *trailing_shape)
    return torch.cat((q, k, v), dim=1).reshape(-1, *trailing_shape).contiguous()


def _load_ngram_table(reader: SafetensorReader, hf_prefix: str, text_config) -> torch.Tensor:
    """Concatenate shard_0..shard_{N-1} into the padded embedding table.

    Shards are contiguous row chunks. Allocate once and copy one shard at a
    time so peak host memory is table + one shard, not table + all shards.
    """
    parts = int(getattr(text_config, "split_ngram_parts", 128))
    base = f"{hf_prefix}.ple.ple_embedding.ngram_embedding.shard"
    first = reader.get_tensor(f"{base}_0.weight")
    rows, dim = first.shape
    table = torch.empty((rows * parts, dim), dtype=first.dtype)
    table[:rows].copy_(first)
    del first
    for index in range(1, parts):
        shard = reader.get_tensor(f"{base}_{index}.weight")
        if shard.shape != (rows, dim):
            raise ValueError(f"ngram shard {index} shape {tuple(shard.shape)} != {(rows, dim)}")
        table[index * rows : (index + 1) * rows].copy_(shard)
        del shard
    return table


def qwen4_moe_hf_tensor(name: str, reader: SafetensorReader, hf_config) -> torch.Tensor:
    name = strip_mcore_wrappers(name)
    text_config = getattr(hf_config, "text_config", hf_config)

    direct = {
        "embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
        "output_layer.weight": "lm_head.weight",
    }
    if name in direct:
        return reader.get_tensor(direct[name])

    layer_match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
    if not layer_match:
        raise KeyError(f"Unsupported Qwen4 Megatron parameter {name!r}")
    layer_idx, rest = layer_match.groups()
    hf_prefix = f"model.language_model.layers.{layer_idx}"

    # Hyper-connections (attn/mlp branches and the global final mixer).
    if rest.startswith(("attn_hyper_connection.", "mlp_hyper_connection.")):
        return reader.get_tensor(f"{hf_prefix}.{rest}")
    if rest.startswith("hyper_connection_mixer."):
        return reader.get_tensor(f"model.language_model.{rest}")

    # PLE / engram (HF layer index 1).
    if rest.startswith("ple."):
        if rest == "ple.ple_embedding.ngram_embedding.weight":
            return _load_ngram_table(reader, hf_prefix, text_config)
        return reader.get_tensor(f"{hf_prefix}.{rest}")

    # GDN layers (mcore CP-capable GatedDeltaNet).
    if rest == "self_attention.in_proj.weight":
        parts = [
            reader.get_tensor(f"{hf_prefix}.linear_attn.{name}.weight")
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        ]
        return torch.cat(parts, dim=0)
    gdn_direct = {
        "self_attention.conv1d.weight": "linear_attn.conv1d.weight",
        "self_attention.dt_bias": "linear_attn.dt_bias",
        "self_attention.A_log": "linear_attn.A_log",
        "self_attention.out_norm.weight": "linear_attn.norm.weight",
        "self_attention.out_proj.weight": "linear_attn.out_proj.weight",
    }
    if rest in gdn_direct:
        return reader.get_tensor(f"{hf_prefix}.{gdn_direct[rest]}")

    # Legacy HF-style GDN module (kept for compatibility).
    if rest.startswith("self_attention.linear_attn."):
        suffix = rest.removeprefix("self_attention.")
        return reader.get_tensor(f"{hf_prefix}.{suffix}")

    # Dense (QSA) attention layers.
    if rest.startswith("self_attention.indexer."):
        suffix = rest.removeprefix("self_attention.")
        return reader.get_tensor(f"{hf_prefix}.self_attn.{suffix}")
    if rest == "self_attention.linear_proj.weight":
        return reader.get_tensor(f"{hf_prefix}.self_attn.o_proj.weight")
    if rest == "self_attention.linear_qkv.weight":
        return _merge_qkv(reader, f"{hf_prefix}.self_attn", text_config, "weight")
    if rest == "self_attention.q_layernorm.weight":
        return reader.get_tensor(f"{hf_prefix}.self_attn.q_norm.weight")
    if rest == "self_attention.k_layernorm.weight":
        return reader.get_tensor(f"{hf_prefix}.self_attn.k_norm.weight")
    if rest in {"self_attention.input_layernorm.weight", "self_attention.linear_qkv.layer_norm_weight"}:
        raise KeyError(f"Qwen4 has no input layernorm, but Megatron asked for {name!r}")

    # MoE.
    if rest in {"mlp.linear_fc1.layer_norm_weight", "pre_mlp_layernorm.weight"}:
        raise KeyError(f"Qwen4 has no post-attention layernorm, but Megatron asked for {name!r}")
    if rest == "mlp.router.weight":
        return reader.get_tensor(f"{hf_prefix}.mlp.gate.weight")
    if rest == "mlp.router.expert_bias":
        raise KeyError(f"Qwen4 has no router expert bias, but Megatron asked for {name!r}")

    expert_match = re.fullmatch(r"mlp\.experts\.linear_fc([12])(?:\.weight)?(\d+)?", rest)
    if expert_match:
        projection, expert_idx = expert_match.groups()
        suffix = "gate_up_proj" if projection == "1" else "down_proj"
        tensor = reader.get_tensor(f"{hf_prefix}.mlp.experts.{suffix}")
        return tensor if expert_idx is None else tensor[int(expert_idx)].contiguous()

    shared_mapping = {
        "mlp.shared_experts.linear_fc1.weight": ("gate_proj.weight", "up_proj.weight"),
        "mlp.shared_experts.linear_fc2.weight": ("down_proj.weight",),
        "mlp.shared_experts.gate_weight": ("../shared_expert_gate.weight",),
    }
    if rest in shared_mapping:
        tensors = []
        for suffix in shared_mapping[rest]:
            if suffix.startswith("../"):
                key = f"{hf_prefix}.mlp.{suffix.removeprefix('../')}"
            else:
                key = f"{hf_prefix}.mlp.shared_expert.{suffix}"
            tensors.append(reader.get_tensor(key))
        return tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)

    raise KeyError(f"Unsupported Qwen4 Megatron parameter {name!r}")
