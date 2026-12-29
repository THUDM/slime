import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from slime.backends.megatron_utils import hf_checkpoint_saver
from slime.backends.megatron_utils.hf_checkpoint_saver import (
    _clear_existing_hf_weights,
    _copy_hf_assets,
    _finalize_distributed_shards,
    _finalize_local_shards,
    _plan_shard_finalization,
    _SafetensorShardWriter,
    _write_pending_chunk,
    save_hf_model_to_path,
)
from slime.backends.megatron_utils.hf_to_megatron.common import SafetensorReader
from slime.backends.megatron_utils.hf_to_megatron.qwen3_5 import qwen3_5_hf_tensor
from slime.backends.megatron_utils.megatron_to_hf import _convert_to_hf_core
from slime.backends.megatron_utils.megatron_to_hf.qwen3_5 import (
    Qwen3_5RoutedExpertPacker,
    convert_qwen3_5_to_hf,
    should_pack_qwen3_5_routed_experts,
)

NUM_GPUS = 0


def test_copy_hf_assets_keeps_quantized_config_and_skips_weights(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()

    config = {"model_type": "tiny", "quantization_config": {"quant_method": "fp8"}}
    (src / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (src / "model-00001-of-00001.safetensors").write_bytes(b"weight")
    (src / "pytorch_model.bin").write_bytes(b"weight")

    _copy_hf_assets(str(src), dst)

    assert json.loads((dst / "config.json").read_text(encoding="utf-8")) == config
    assert (dst / "tokenizer.json").exists()
    assert not (dst / "model.safetensors.index.json").exists()
    assert not (dst / "model-00001-of-00001.safetensors").exists()
    assert not (dst / "pytorch_model.bin").exists()


def test_clear_existing_hf_weights_removes_old_weight_files_only(tmp_path: Path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"weight")
    (tmp_path / "pytorch_model.bin").write_bytes(b"weight")

    _clear_existing_hf_weights(tmp_path)

    assert (tmp_path / "config.json").exists()
    assert not (tmp_path / "model.safetensors.index.json").exists()
    assert not (tmp_path / "model-00001-of-00001.safetensors").exists()
    assert not (tmp_path / "pytorch_model.bin").exists()


def test_save_hf_model_to_path_rejects_origin_checkpoint(tmp_path: Path):
    args = SimpleNamespace(hf_checkpoint=str(tmp_path))

    with pytest.raises(ValueError, match="same directory as --hf-checkpoint"):
        save_hf_model_to_path(args, tmp_path, model=None)


def test_safetensor_shard_writer_writes_hf_index(tmp_path: Path):
    writer = _SafetensorShardWriter(tmp_path, enabled=True)
    writer.write([("layers.0.weight", torch.ones(2, 2)), ("layers.0.weight_scale", torch.ones(1))], shard_idx=0)
    writer.write([("layers.1.weight", torch.zeros(2, 2))], shard_idx=1)
    writer.finalize()

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["metadata"]["total_size"] == 36
    assert index["weight_map"] == {
        "layers.0.weight": "model-00001-of-00002.safetensors",
        "layers.0.weight_scale": "model-00001-of-00002.safetensors",
        "layers.1.weight": "model-00002-of-00002.safetensors",
    }

    shard0 = load_file(tmp_path / "model-00001-of-00002.safetensors")
    shard1 = load_file(tmp_path / "model-00002-of-00002.safetensors")
    assert torch.equal(shard0["layers.0.weight"], torch.ones(2, 2))
    assert torch.equal(shard1["layers.1.weight"], torch.zeros(2, 2))


def test_finalize_shard_files_merges_node_writer_states(tmp_path: Path):
    writer0 = _SafetensorShardWriter(tmp_path, enabled=True)
    writer1 = _SafetensorShardWriter(tmp_path, enabled=True)

    writer0.write([("layers.0.weight", torch.ones(2, 2))], shard_idx=0)
    writer1.write([("layers.1.weight", torch.zeros(2, 2))], shard_idx=1)

    # each rank renames its own files off the shared plan; rank 0 writes the index
    states = [writer0.state(), writer1.state()]
    for rank, state in enumerate(states):
        _finalize_local_shards(tmp_path, state, states, write_index=rank == 0)

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["metadata"]["total_size"] == 32
    assert index["weight_map"] == {
        "layers.0.weight": "model-00001-of-00002.safetensors",
        "layers.1.weight": "model-00002-of-00002.safetensors",
    }
    assert not (tmp_path / "model-00001.safetensors").exists()
    assert not (tmp_path / "model-00002.safetensors").exists()

    shard0 = load_file(tmp_path / "model-00001-of-00002.safetensors")
    shard1 = load_file(tmp_path / "model-00002-of-00002.safetensors")
    assert torch.equal(shard0["layers.0.weight"], torch.ones(2, 2))
    assert torch.equal(shard1["layers.1.weight"], torch.zeros(2, 2))


def test_pending_chunk_write_flushes_incomplete_node_group(tmp_path: Path):
    num_nodes = 3
    writers = [_SafetensorShardWriter(tmp_path, enabled=True) for _ in range(num_nodes)]
    pending_writes = [None] * num_nodes

    for chunk_idx in range(5):
        node_rank = chunk_idx % num_nodes
        pending_writes[node_rank] = (
            chunk_idx,
            [(f"layers.{chunk_idx}.weight", torch.full((1,), chunk_idx, dtype=torch.float32))],
        )

        if (chunk_idx + 1) % num_nodes == 0:
            for i, writer in enumerate(writers):
                pending_writes[i] = _write_pending_chunk(writer, pending_writes[i])

    for i, writer in enumerate(writers):
        pending_writes[i] = _write_pending_chunk(writer, pending_writes[i])

    states = [writer.state() for writer in writers]
    for rank, state in enumerate(states):
        _finalize_local_shards(tmp_path, state, states, write_index=rank == 0)

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["weight_map"] == {f"layers.{i}.weight": f"model-{i + 1:05d}-of-00005.safetensors" for i in range(5)}


def _build_synthetic_qwen35_moe_megatron_params(
    *,
    num_layers: int = 2,
    num_experts: int = 6,
    hidden_size: int = 8,
    inter_size: int = 4,
) -> tuple[SimpleNamespace, dict[str, torch.Tensor]]:
    args = SimpleNamespace(
        num_experts=num_experts,
        hidden_size=hidden_size,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=2,
        model_name=None,
    )
    params: dict[str, torch.Tensor] = {
        "module.module.embedding.word_embeddings.weight": torch.arange(24, dtype=torch.bfloat16).reshape(
            3, hidden_size
        ),
        "module.module.decoder.final_layernorm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
        "module.module.output_layer.weight": torch.arange(24, dtype=torch.bfloat16).reshape(3, hidden_size) + 3,
    }
    for layer_id in range(num_layers):
        params[f"module.module.decoder.layers.{layer_id}.pre_mlp_layernorm.weight"] = torch.full(
            (hidden_size,), layer_id + 1, dtype=torch.bfloat16
        )
        params[f"module.module.decoder.layers.{layer_id}.mlp.shared_experts.linear_fc1.weight"] = torch.full(
            (2 * inter_size, hidden_size), layer_id + 2, dtype=torch.bfloat16
        )
        for expert_id in range(num_experts):
            base = layer_id * 1000 + expert_id * 10
            fc1 = (
                torch.arange(2 * inter_size * hidden_size, dtype=torch.bfloat16).reshape(2 * inter_size, hidden_size)
                + base
            )
            fc2 = (
                torch.arange(hidden_size * inter_size, dtype=torch.bfloat16).reshape(hidden_size, inter_size)
                + base
                + 5
            )
            params[f"module.module.decoder.layers.{layer_id}.mlp.experts.linear_fc1.weight{expert_id}"] = fc1
            params[f"module.module.decoder.layers.{layer_id}.mlp.experts.linear_fc2.weight{expert_id}"] = fc2

    for expert_id in range(2):
        params[f"module.module.mtp.layers.0.transformer_layer.mlp.experts.linear_fc1.weight{expert_id}"] = torch.full(
            (2 * inter_size, hidden_size), 70 + expert_id, dtype=torch.bfloat16
        )
        params[f"module.module.mtp.layers.0.transformer_layer.mlp.experts.linear_fc2.weight{expert_id}"] = torch.full(
            (hidden_size, inter_size), 80 + expert_id, dtype=torch.bfloat16
        )
    return args, params


def _install_fake_save_runtime(
    monkeypatch, args: SimpleNamespace, megatron_params: dict[str, torch.Tensor], chunk_len: int = 5
):
    sorted_items = sorted(megatron_params.items())

    class FakeIterator:
        def get_hf_weight_chunks(
            self, local_weights, *, progress_desc="Save HF checkpoint", should_convert_chunk=None
        ):
            assert set(local_weights) == set(megatron_params)
            for chunk_idx, start in enumerate(range(0, len(sorted_items), chunk_len)):
                if should_convert_chunk is not None and not should_convert_chunk(chunk_idx):
                    yield []
                    continue
                chunk: list[tuple[str, torch.Tensor]] = []
                for name, tensor in sorted_items[start : start + chunk_len]:
                    chunk.extend(convert_qwen3_5_to_hf(args, name, tensor))
                yield chunk

    monkeypatch.setattr(
        hf_checkpoint_saver,
        "_create_hf_weight_iterator",
        lambda **_kwargs: (dict(megatron_params), FakeIterator()),
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model_name", "num_experts", "quant_cfg", "expected"),
    [
        ("qwen3_5_moe", 4, None, True),
        ("qwen3_5moeconfig", 4, {}, True),
        ("qwen3.5-35b-a3b", 4, None, True),
        ("qwen3.5-122b-a10b", 4, SimpleNamespace(quant_method=None), True),
        ("qwen3_5_moe", 4, {"quant_method": "fp8"}, False),
        ("qwen3_5_moe", 4, {"quant_method": "compressed-tensors"}, False),
        ("qwen3_5_moe", 4, SimpleNamespace(quant_method="fp8"), False),
        ("qwen3_5", 0, None, False),
        ("qwen3_5", None, None, False),
        ("qwen3_next", 4, None, False),
        ("qwen3_moe", 4, None, False),
    ],
)
def test_should_pack_qwen35_routed_experts_matches_converter_dispatch(
    model_name: str, num_experts, quant_cfg, expected: bool
):
    args = SimpleNamespace(num_experts=num_experts, q_lora_rank=None)
    assert should_pack_qwen3_5_routed_experts(args, model_name, quant_cfg) is expected
    if expected:
        converted = _convert_to_hf_core(
            args,
            model_name,
            "module.module.embedding.word_embeddings.weight",
            torch.ones(2, 4),
        )
        assert converted[0][0] == "model.language_model.embed_tokens.weight"


@pytest.mark.unit
def test_save_hf_model_to_path_packs_qwen35_experts_across_node_writers(tmp_path: Path, monkeypatch):
    origin_dir = tmp_path / "origin"
    save_dir = tmp_path / "saved"
    origin_dir.mkdir()
    (origin_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_moe", "tie_word_embeddings": False}),
        encoding="utf-8",
    )
    (origin_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    args, megatron_params = _build_synthetic_qwen35_moe_megatron_params()
    args.hf_checkpoint = str(origin_dir)
    _install_fake_save_runtime(monkeypatch, args, megatron_params, chunk_len=5)

    # Simulate two node writers running save_hf_model_to_path against the same directory,
    # deferring distributed finalization until both node writers finish writing their shards.
    num_save_nodes = 2
    captured_states: list[dict] = []
    for node_rank in range(num_save_nodes):
        monkeypatch.setattr(hf_checkpoint_saver, "_is_global_rank_zero", lambda r=node_rank: r == 0)
        monkeypatch.setattr(
            hf_checkpoint_saver,
            "_get_node_save_layout",
            lambda _args, r=node_rank: (num_save_nodes, r, True, [0, 8]),
        )
        monkeypatch.setattr(
            hf_checkpoint_saver,
            "_finalize_distributed_shards",
            lambda _path, state: captured_states.append(state),
        )
        save_hf_model_to_path(args, save_dir, model=None, model_name="qwen3_5_moe", quantization_config=None)

    assert len(captured_states) == 2
    node0_keys = set(captured_states[0]["weight_map"])
    node1_keys = set(captured_states[1]["weight_map"])
    assert node0_keys.isdisjoint(node1_keys)
    assert {
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.1.mlp.experts.down_proj",
    }.issubset(node0_keys)
    assert {
        "model.language_model.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.1.mlp.experts.gate_up_proj",
    }.issubset(node1_keys)

    for rank, state in enumerate(captured_states):
        _finalize_local_shards(save_dir, state, captured_states, write_index=rank == 0)

    reader = SafetensorReader(save_dir)
    for layer_id in range(2):
        assert f"model.language_model.layers.{layer_id}.mlp.experts.gate_up_proj" in reader
        assert f"model.language_model.layers.{layer_id}.mlp.experts.down_proj" in reader
    assert not any(
        key.startswith("model.language_model.layers.") and ".mlp.experts." in key and key.endswith(".weight")
        for key in reader.weight_map
    )
    assert "mtp.layers.0.mlp.experts.0.gate_proj.weight" in reader
    assert "mtp.layers.0.mlp.experts.0.up_proj.weight" in reader
    assert "mtp.layers.0.mlp.experts.0.down_proj.weight" in reader

    hf_config = SimpleNamespace(model_type="qwen3_5_moe", tie_word_embeddings=False)
    for name, expected in megatron_params.items():
        restored = qwen3_5_hf_tensor(name, reader, hf_config)
        assert torch.equal(restored, expected), f"Mismatch on {name}"


@pytest.mark.unit
@pytest.mark.parametrize("num_save_nodes", [1, 3])
def test_save_hf_model_to_path_disjoint_shards_across_single_and_three_writers(
    tmp_path: Path, monkeypatch, num_save_nodes: int
):
    origin_dir = tmp_path / "origin"
    save_dir = tmp_path / f"saved_n{num_save_nodes}"
    origin_dir.mkdir()
    (origin_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_moe", "tie_word_embeddings": False}),
        encoding="utf-8",
    )

    args, megatron_params = _build_synthetic_qwen35_moe_megatron_params(num_layers=3, num_experts=4)
    args.hf_checkpoint = str(origin_dir)
    # chunk_len=3 leaves an incomplete trailing node group for num_save_nodes=3, while
    # chunk_len=64 on num_save_nodes=1 completes multiple 3D expert tensors in one chunk.
    chunk_len = 64 if num_save_nodes == 1 else 3
    _install_fake_save_runtime(monkeypatch, args, megatron_params, chunk_len=chunk_len)

    captured_states: list[dict] = []
    writer_ranks = [i * 8 for i in range(num_save_nodes)]
    for node_rank in range(num_save_nodes):
        monkeypatch.setattr(hf_checkpoint_saver, "_is_global_rank_zero", lambda r=node_rank: r == 0)
        monkeypatch.setattr(
            hf_checkpoint_saver,
            "_get_node_save_layout",
            lambda _args, r=node_rank: (num_save_nodes, r, True, writer_ranks),
        )
        monkeypatch.setattr(
            hf_checkpoint_saver,
            "_finalize_distributed_shards",
            lambda _path, state: captured_states.append(state),
        )
        save_hf_model_to_path(args, save_dir, model=None, model_name="qwen3_5moeconfig", quantization_config=None)

    seen_keys: set[str] = set()
    seen_files: set[str] = set()
    for state in captured_states:
        state_keys = set(state["weight_map"])
        state_files = set(state["shard_files"])
        assert seen_keys.isdisjoint(state_keys)
        assert seen_files.isdisjoint(state_files)
        seen_keys.update(state_keys)
        seen_files.update(state_files)

    for rank, state in enumerate(captured_states):
        _finalize_local_shards(save_dir, state, captured_states, write_index=rank == 0)

    reader = SafetensorReader(save_dir)
    hf_config = SimpleNamespace(model_type="qwen3_5_moe", tie_word_embeddings=False)
    for name, expected in megatron_params.items():
        assert torch.equal(qwen3_5_hf_tensor(name, reader, hf_config), expected)


@pytest.mark.unit
def test_save_hf_model_to_path_roundtrips_vl_language_model_wrapper_names(tmp_path: Path, monkeypatch):
    origin_dir = tmp_path / "origin_vl"
    save_dir = tmp_path / "saved_vl"
    origin_dir.mkdir()
    (origin_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_moe", "tie_word_embeddings": False}),
        encoding="utf-8",
    )

    args, base_params = _build_synthetic_qwen35_moe_megatron_params(num_layers=2, num_experts=3)
    megatron_params = {
        (
            name.replace("module.module.decoder.", "module.module.language_model.decoder.")
            if ".decoder." in name
            else name
        ): t
        for name, t in base_params.items()
    }
    args.hf_checkpoint = str(origin_dir)
    _install_fake_save_runtime(monkeypatch, args, megatron_params, chunk_len=7)
    save_hf_model_to_path(args, save_dir, model=None, model_name="qwen3.5-35b-a3b", quantization_config=None)

    reader = SafetensorReader(save_dir)
    hf_config = SimpleNamespace(model_type="qwen3_5_moe", tie_word_embeddings=False)
    for name, expected in megatron_params.items():
        assert torch.equal(qwen3_5_hf_tensor(name, reader, hf_config), expected)


@pytest.mark.unit
def test_save_hf_model_to_path_keeps_2d_experts_when_quantized(tmp_path: Path, monkeypatch):
    origin_dir = tmp_path / "origin_fp8"
    save_dir = tmp_path / "saved_fp8"
    origin_dir.mkdir()
    quant_cfg = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    (origin_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_moe", "quantization_config": quant_cfg}),
        encoding="utf-8",
    )

    args, megatron_params = _build_synthetic_qwen35_moe_megatron_params(num_layers=1, num_experts=2)
    args.hf_checkpoint = str(origin_dir)
    _install_fake_save_runtime(monkeypatch, args, megatron_params, chunk_len=4)

    save_hf_model_to_path(args, save_dir, model=None, model_name="qwen3_5_moe", quantization_config=quant_cfg)

    reader = SafetensorReader(save_dir)
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in reader
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in reader
    assert "model.language_model.layers.0.mlp.experts.1.down_proj.weight" in reader


@pytest.mark.unit
def test_plan_shard_finalization_propagates_rank_error_without_writing_index(tmp_path: Path):
    writer0 = _SafetensorShardWriter(tmp_path, enabled=True)
    writer0.write([("layers.0.weight", torch.ones(2, 2))], shard_idx=0)
    failed_state = {
        "total_size": 0,
        "weight_map": {},
        "shard_files": [],
        "error": "ValueError: Incomplete Qwen3.5 gate_up_proj experts for layer 0",
    }
    states = [writer0.state(), failed_state]

    with pytest.raises(RuntimeError, match="Incomplete Qwen3.5 gate_up_proj"):
        _plan_shard_finalization(states)
    with pytest.raises(RuntimeError, match="Incomplete Qwen3.5 gate_up_proj"):
        _finalize_local_shards(tmp_path, states[0], states, write_index=True)
    assert not (tmp_path / "model.safetensors.index.json").exists()

    with pytest.raises(RuntimeError, match="Incomplete Qwen3.5 gate_up_proj"):
        _finalize_distributed_shards(tmp_path, failed_state)
    assert not (tmp_path / "model.safetensors.index.json").exists()


@pytest.mark.unit
def test_qwen35_routed_expert_packer_rejects_incomplete_or_duplicate_experts():
    packer = Qwen3_5RoutedExpertPacker(num_experts=2, owns_tensor=lambda layer_idx, _fused: layer_idx % 2 == 1)
    w = torch.ones(4, 8)
    # Layer 0 is unowned on this writer, yet duplicate/completeness/shape/dtype invariants still apply.
    assert packer.pack([("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", w)]) == []
    with pytest.raises(ValueError, match="Duplicate Qwen3.5 routed expert"):
        packer.pack([("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", w)])
    with pytest.raises(ValueError, match="Incomplete Qwen3.5 gate_up_proj"):
        packer.verify_complete()
    with pytest.raises(ValueError, match="Inconsistent gate_up_proj expert shape"):
        packer.pack([("model.language_model.layers.0.mlp.experts.1.gate_proj.weight", torch.ones(5, 8))])
    with pytest.raises(ValueError, match="Inconsistent gate_up_proj expert dtype"):
        packer.pack([("model.language_model.layers.0.mlp.experts.1.gate_proj.weight", w.to(torch.bfloat16))])
    with pytest.raises(ValueError, match="out of range"):
        packer.pack([("model.language_model.layers.0.mlp.experts.2.gate_proj.weight", w)])
    fused_3d = ("model.language_model.layers.1.mlp.experts.gate_up_proj", torch.ones(2, 8, 8))
    assert packer.pack([fused_3d]) == [fused_3d]


@pytest.mark.unit
def test_qwen35_routed_expert_packer_handles_noncontiguous_and_post_completion_duplicates():
    packer = Qwen3_5RoutedExpertPacker(num_experts=2)
    full = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    noncontig_down0 = full[:, :4]
    noncontig_down1 = full[:, 4:]
    assert not noncontig_down0.is_contiguous()

    assert packer.pack([("model.language_model.layers.0.mlp.experts.0.down_proj.weight", noncontig_down0)]) == []
    with pytest.raises(ValueError, match="Duplicate Qwen3.5 routed expert"):
        packer.pack([("model.language_model.layers.0.mlp.experts.0.down_proj.weight", noncontig_down0)])
    with pytest.raises(ValueError, match="Incomplete Qwen3.5 down_proj"):
        packer.verify_complete()

    completed = packer.pack([("model.language_model.layers.0.mlp.experts.1.down_proj.weight", noncontig_down1)])
    assert len(completed) == 1
    name, fused = completed[0]
    assert name == "model.language_model.layers.0.mlp.experts.down_proj"
    assert torch.equal(fused, torch.stack((noncontig_down0, noncontig_down1), dim=0))
    packer.verify_complete()

    with pytest.raises(ValueError, match="Duplicate Qwen3.5 routed expert"):
        packer.pack([("model.language_model.layers.0.mlp.experts.0.down_proj.weight", noncontig_down0)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
