"""CPU unit tests for Qwen4 HF<->Megatron weight converters."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
NUM_GPUS = 0


def load_functions(relative, names, **namespace):
    path = ROOT / relative
    definitions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec("from __future__ import annotations\n" + "\n\n".join(ast.unparse(n) for n in definitions), namespace)
    return namespace


def hf_converter_functions():
    return load_functions(
        "slime/backends/megatron_utils/hf_to_megatron/qwen4_moe.py",
        {"_merge_qkv", "_load_ngram_table", "qwen4_moe_hf_tensor"},
        torch=torch,
        re=re,
        SafetensorReader=object,
        strip_mcore_wrappers=lambda name: name.removeprefix("module.module."),
    )


def megatron_converter_functions(*, gdn_config=None):
    return load_functions(
        "slime/backends/megatron_utils/megatron_to_hf/qwen4_moe.py",
        {"_split_qkv", "convert_qwen4_moe_to_hf"},
        torch=torch,
        re=re,
        strip_mcore_wrappers=lambda name: name.removeprefix("module.module."),
        _text_config=lambda path: gdn_config,
    )


def make_attention_config():
    return SimpleNamespace(num_key_value_heads=2, num_attention_heads=6, head_dim=2, split_ngram_parts=3)


def make_attention_args():
    return SimpleNamespace(num_query_groups=2, num_attention_heads=6, kv_channels=2, hidden_size=8)


def test_merge_split_qkv_roundtrip():
    torch.manual_seed(0)
    hidden = 8
    q = torch.randn(24, hidden)
    k = torch.randn(4, hidden)
    v = torch.randn(4, hidden)
    tensors = {
        "model.language_model.layers.0.self_attn.q_proj.weight": q,
        "model.language_model.layers.0.self_attn.k_proj.weight": k,
        "model.language_model.layers.0.self_attn.v_proj.weight": v,
    }
    reader = SimpleNamespace(get_tensor=tensors.__getitem__)
    hf = hf_converter_functions()
    megatron = megatron_converter_functions()
    merged = hf["_merge_qkv"](reader, "model.language_model.layers.0.self_attn", make_attention_config(), "weight")
    assert merged.shape == (32, hidden)  # (num_groups * (2 * queries_per_group + 2) * head_dim, hidden)
    q_out, k_out, v_out = megatron["_split_qkv"](make_attention_args(), merged)
    assert torch.equal(q_out, q)
    assert torch.equal(k_out, k)
    assert torch.equal(v_out, v)


def test_qwen4_moe_hf_tensor_qkv_and_experts():
    torch.manual_seed(0)
    hidden = 8
    q = torch.randn(24, hidden)
    k = torch.randn(4, hidden)
    v = torch.randn(4, hidden)
    gate_up = torch.randn(3, 4, hidden)
    down = torch.randn(3, hidden, 2)
    tensors = {
        "model.language_model.layers.0.self_attn.q_proj.weight": q,
        "model.language_model.layers.0.self_attn.k_proj.weight": k,
        "model.language_model.layers.0.self_attn.v_proj.weight": v,
        "model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up,
        "model.language_model.layers.0.mlp.experts.down_proj": down,
        "model.language_model.embed_tokens.weight": torch.randn(4, hidden),
        "lm_head.weight": torch.randn(4, hidden),
    }
    reader = SimpleNamespace(get_tensor=tensors.__getitem__)
    hf = hf_converter_functions()
    qkv = hf["qwen4_moe_hf_tensor"](
        "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
        reader,
        make_attention_config(),
    )
    assert torch.equal(
        qkv, hf["_merge_qkv"](reader, "model.language_model.layers.0.self_attn", make_attention_config(), "weight")
    )
    assert torch.equal(
        hf["qwen4_moe_hf_tensor"]("decoder.layers.0.mlp.experts.linear_fc1.weight1", reader, make_attention_config()),
        gate_up[1],
    )
    assert torch.equal(
        hf["qwen4_moe_hf_tensor"]("decoder.layers.0.mlp.experts.linear_fc2", reader, make_attention_config()),
        down,
    )
    assert torch.equal(
        hf["qwen4_moe_hf_tensor"]("embedding.word_embeddings.weight", reader, make_attention_config()),
        tensors["model.language_model.embed_tokens.weight"],
    )
    assert torch.equal(
        hf["qwen4_moe_hf_tensor"]("output_layer.weight", reader, make_attention_config()),
        tensors["lm_head.weight"],
    )


def test_load_ngram_table_concatenates_shards():
    shards = [torch.full((2, 4), float(i)) for i in range(3)]
    reader = SimpleNamespace(get_tensor=lambda name: shards[int(name.rsplit("_", 1)[1].split(".")[0])])
    hf = hf_converter_functions()
    table = hf["_load_ngram_table"](reader, "model.language_model.layers.1", SimpleNamespace(split_ngram_parts=3))
    assert torch.equal(table, torch.cat(shards, dim=0))
    bad_reader = SimpleNamespace(
        get_tensor=lambda name: shards[0] if "_0." in name else torch.zeros(3, 4),
    )
    with pytest.raises(ValueError, match="ngram shard 1 shape"):
        hf["_load_ngram_table"](bad_reader, "model.language_model.layers.1", SimpleNamespace(split_ngram_parts=3))


def test_qwen4_moe_hf_tensor_gdn_projection_order():
    hidden = 8
    weights = {
        name: torch.full((rows, hidden), float(i + 1))
        for i, (name, rows) in enumerate([("in_proj_qkv", 12), ("in_proj_z", 8), ("in_proj_b", 2), ("in_proj_a", 2)])
    }
    tensors = {f"model.language_model.layers.0.linear_attn.{name}.weight": tensor for name, tensor in weights.items()}
    reader = SimpleNamespace(get_tensor=tensors.__getitem__)
    hf = hf_converter_functions()
    result = hf["qwen4_moe_hf_tensor"](
        "decoder.layers.0.self_attention.in_proj.weight", reader, make_attention_config()
    )
    assert torch.equal(result, torch.cat(list(weights.values()), dim=0))


def test_megatron_to_hf_qkv_and_gdn_conversion():
    torch.manual_seed(0)
    hidden = 8
    megatron = megatron_converter_functions()
    param = torch.randn(32, hidden)
    converted = dict(
        megatron["convert_qwen4_moe_to_hf"](
            make_attention_args(), "decoder.layers.0.self_attention.linear_qkv.weight", param
        )
    )
    q, k, v = megatron["_split_qkv"](make_attention_args(), param)
    assert torch.equal(converted["model.language_model.layers.0.self_attn.q_proj.weight"], q)
    assert torch.equal(converted["model.language_model.layers.0.self_attn.k_proj.weight"], k)
    assert torch.equal(converted["model.language_model.layers.0.self_attn.v_proj.weight"], v)

    gdn_config = SimpleNamespace(
        linear_num_key_heads=2,
        linear_key_head_dim=2,
        linear_num_value_heads=4,
        linear_value_head_dim=2,
    )
    megatron_gdn = megatron_converter_functions(gdn_config=gdn_config)
    param = torch.randn(4 + 4 + 8 + 8 + 4 + 4, hidden)
    converted = dict(
        megatron_gdn["convert_qwen4_moe_to_hf"](
            SimpleNamespace(hf_checkpoint="unused"),
            "decoder.layers.0.self_attention.in_proj.weight",
            param,
        )
    )
    expected = param.split([4, 4, 8, 8, 4, 4], dim=0)
    assert torch.equal(
        converted["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"],
        torch.cat(expected[:3], dim=0),
    )
    assert torch.equal(converted["model.language_model.layers.0.linear_attn.in_proj_z.weight"], expected[3])
    assert torch.equal(converted["model.language_model.layers.0.linear_attn.in_proj_b.weight"], expected[4])
    assert torch.equal(converted["model.language_model.layers.0.linear_attn.in_proj_a.weight"], expected[5])


def test_megatron_to_hf_expert_and_ple_mapping():
    megatron = megatron_converter_functions()
    gate_up = torch.arange(16).reshape(4, 4)
    converted = dict(
        megatron["convert_qwen4_moe_to_hf"](
            make_attention_args(), "decoder.layers.2.mlp.experts.linear_fc1.weight1", gate_up
        )
    )
    assert torch.equal(converted["model.language_model.layers.2.mlp.experts.1.gate_proj.weight"], gate_up[:2])
    assert torch.equal(converted["model.language_model.layers.2.mlp.experts.1.up_proj.weight"], gate_up[2:])

    down = torch.arange(8).reshape(2, 4)
    converted = dict(
        megatron["convert_qwen4_moe_to_hf"](
            make_attention_args(), "decoder.layers.2.mlp.experts.linear_fc2.weight0", down
        )
    )
    assert torch.equal(converted["model.language_model.layers.2.mlp.experts.0.down_proj.weight"], down)
    assert (
        megatron["convert_qwen4_moe_to_hf"](
            make_attention_args(),
            "decoder.layers.1.ple.ple_embedding.ngram_embedding.weight",
            torch.zeros(2, 2),
        )
        == []
    )
    small = megatron["convert_qwen4_moe_to_hf"](
        make_attention_args(), "decoder.layers.1.ple.ple_proj.weight", torch.zeros(2, 2)
    )
    assert small[0][0] == "model.language_model.layers.1.ple.ple_proj.weight"
