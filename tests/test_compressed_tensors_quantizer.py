"""CPU unit tests for compressed-tensors INT4 quantization and packing helpers."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

# Mount slime.backends.megatron_utils without Megatron's runtime patch init in CPU CI.
try:
    _has_megatron = importlib.util.find_spec("megatron.core") is not None
except ModuleNotFoundError:
    _has_megatron = False
if not _has_megatron:
    import slime.backends  # noqa: F401

    _megatron_utils = types.ModuleType("slime.backends.megatron_utils")
    _megatron_utils.__path__ = [str(Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils")]
    sys.modules.setdefault("slime.backends.megatron_utils", _megatron_utils)

from slime.backends.megatron_utils.megatron_to_hf.processors import quantizer_compressed_tensors as qct  # noqa: E402

NUM_GPUS = 0


def _load_int4_direct_tool():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "convert_hf_to_int4_direct.py"
    spec = importlib.util.spec_from_file_location("convert_hf_to_int4_direct", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def int4_modules():
    pytest.importorskip("safetensors")
    return [qct, _load_int4_direct_tool()]


@pytest.mark.unit
def test_ignore_rules_enforce_module_boundaries_and_anchored_regexes(monkeypatch):
    def fake_pack_layer(param, group_size, sym):
        rows, cols = param.shape
        return (
            torch.zeros((rows, cols // 8), dtype=torch.int32, device=param.device),
            torch.ones((rows, cols // group_size), dtype=torch.float32, device=param.device),
            None,
        )

    monkeypatch.setattr(qct, "pack_layer", fake_pack_layer)

    quant_config = {
        "config_groups": {"group_0": {"weights": {"group_size": 8, "symmetric": True}}},
        "ignore": [
            "lm_head",
            "model.layers.0.mlp.gate",
            "model.layers.1",
            "model.layers.2.",
            "re:.*mlp\\.gate$",
        ],
    }
    params = [
        ("lm_head.weight", torch.randn(4, 8)),
        ("lm_head_extra.weight", torch.randn(4, 8)),
        ("model.layers.0.mlp.gate.weight", torch.randn(4, 8)),
        ("model.layers.0.mlp.gate_proj.weight", torch.randn(4, 8)),
        ("model.layers.0.mlp.gate_up_proj.weight", torch.randn(4, 8)),
        ("model.layers.1.self_attn.q_proj.weight", torch.randn(4, 8)),
        ("model.layers.10.self_attn.q_proj.weight", torch.randn(4, 8)),
        ("model.layers.2.mlp.down_proj.weight", torch.randn(4, 8)),
        ("model.layers.20.mlp.down_proj.weight", torch.randn(4, 8)),
        ("model.layers.5.mlp.gate.weight", torch.randn(4, 8)),
        ("model.layers.5.mlp.gate_proj.weight", torch.randn(4, 8)),
        ("model.layers.6.weight_norm.proj.weight", torch.randn(4, 8)),
    ]

    results = dict(qct.quantize_params_compressed_tensors(params, quant_config))

    # Ignored modules stay untouched in full precision.
    for ignored_key in (
        "lm_head.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.2.mlp.down_proj.weight",
        "model.layers.5.mlp.gate.weight",
    ):
        assert ignored_key in results
        assert f"{ignored_key.removesuffix('.weight')}.weight_packed" not in results

    # Non-ignored sibling prefixes and higher-numbered layers must be quantized.
    for quantized_prefix in (
        "lm_head_extra",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.10.self_attn.q_proj",
        "model.layers.20.mlp.down_proj",
        "model.layers.5.mlp.gate_proj",
        "model.layers.6.weight_norm.proj",
    ):
        assert f"{quantized_prefix}.weight" not in results
        assert f"{quantized_prefix}.weight_packed" in results
        assert f"{quantized_prefix}.weight_scale" in results
        shape_tensor = results[f"{quantized_prefix}.weight_shape"]
        assert shape_tensor.device.type == "cpu"
        assert shape_tensor.tolist() == [4, 8]


@pytest.mark.unit
def test_ignore_helper_matches_between_runtime_and_direct_tool(int4_modules):
    rules = ["model.layers.0.mlp.gate", "model.layers.1", "re:.*mlp\\.gate$", "re:.*lm_head.*"]
    cases = [
        ("model.layers.0.mlp.gate.weight", True),
        ("model.layers.0.mlp.gate_proj.weight", False),
        ("model.layers.1.mlp.down_proj.weight", True),
        ("model.layers.10.mlp.down_proj.weight", False),
        ("model.layers.9.mlp.gate.weight", True),
        ("model.layers.9.mlp.gate_proj.weight", False),
        ("lm_head.weight", True),
    ]
    for mod in int4_modules:
        for name, expected in cases:
            assert mod._is_ignored_param(name, rules) is expected


@pytest.mark.unit
def test_quantize_handles_zero_scale_groups_without_nan(int4_modules):
    for mod in int4_modules:
        # Group 0 is all zeros with scale 0; group 1 is non-zero with scale 0.5.
        x = torch.tensor([[0.0] * 8 + [1.0, -1.5, 2.0, -2.5, 3.0, -3.5, 0.5, 0.0]], dtype=torch.float32)
        scale = torch.tensor([[0.0, 0.5]], dtype=torch.float32)

        q_sym = mod.quantize(x, scale, zero_point=None, dtype=torch.int8)
        assert q_sym.dtype == torch.int8
        assert (q_sym[0, :8] == 0).all()
        assert q_sym[0, 8:].tolist() == [2, -3, 4, -5, 6, -7, 1, 0]

        # Asymmetric quantization with zero_point=8 must emit 8 (not 0/NaN) on a zero-scale group.
        zp = torch.tensor([[8.0, 8.0]], dtype=torch.float32)
        q_asym = mod.quantize(x, scale, zero_point=zp, dtype=torch.uint8)
        assert q_asym.dtype == torch.uint8
        assert (q_asym[0, :8] == 8).all()
        assert q_asym[0, 8:].tolist() == [10, 5, 12, 3, 14, 1, 9, 8]


@pytest.mark.unit
def test_pack_to_int32_clamps_out_of_range_lanes_and_supports_dim0(int4_modules):
    def unpack_4bit(packed: torch.Tensor, sym: bool) -> list[int]:
        word = int(packed.item())
        vals = [(word >> (4 * i)) & 0xF for i in range(8)]
        return [v - 8 for v in vals] if sym else vals

    for mod in int4_modules:
        # Valid 4-bit symmetric values round-trip exactly.
        valid = torch.tensor([[-8, -7, -1, 0, 1, 5, 6, 7]], dtype=torch.int8)
        packed_valid = mod.pack_to_int32(valid, 4, sym=True)
        assert unpack_4bit(packed_valid, sym=True) == [-8, -7, -1, 0, 1, 5, 6, 7]

        # Out-of-range lanes (+8 or -128) must clamp to [0, 15] and never carry into neighbor nibbles.
        overflow = torch.tensor([[8, 0, -128, 3, 127, -2, -9, 1]], dtype=torch.int8)
        packed_overflow = mod.pack_to_int32(overflow, 4, sym=True)
        assert unpack_4bit(packed_overflow, sym=True) == [7, 0, -8, 3, 7, -2, -8, 1]

        # Asymmetric values > 15 must clamp to 15 without bleeding into the adjacent nibble.
        asym_overflow = torch.tensor([[16, 0, 255, 5, 0, 15, 2, 1]], dtype=torch.uint8)
        packed_asym = mod.pack_to_int32(asym_overflow, 4, sym=False)
        assert unpack_4bit(packed_asym, sym=False) == [15, 0, 15, 5, 0, 15, 2, 1]

        # packed_dim=0 with no padding previously crashed on .view() after .transpose(0, 1).
        col_vals = torch.arange(16, dtype=torch.uint8).reshape(8, 2) % 16
        packed_dim0 = mod.pack_to_int32(col_vals, 4, packed_dim=0, sym=False)
        assert packed_dim0.shape == (1, 2)
        assert unpack_4bit(packed_dim0[:, 0], sym=False) == col_vals[:, 0].tolist()
        assert unpack_4bit(packed_dim0[:, 1], sym=False) == col_vals[:, 1].tolist()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
