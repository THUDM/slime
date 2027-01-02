"""CPU unit tests for compressed-tensors INT4 quantization and bit packing."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import safetensors.torch
import torch

# Keep CPU unit tests independent of Megatron runtime initialization in megatron_utils/__init__.py.
try:
    _has_megatron = importlib.util.find_spec("megatron.core") is not None
except ModuleNotFoundError:
    _has_megatron = False
if not _has_megatron:
    _megatron_utils = types.ModuleType("slime.backends.megatron_utils")
    _megatron_utils.__path__ = [str(Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils")]
    sys.modules.setdefault("slime.backends.megatron_utils", _megatron_utils)

from slime.backends.megatron_utils.megatron_to_hf.processors import quantizer_compressed_tensors as qct

NUM_GPUS = 0


def _load_direct_converter():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "convert_hf_to_int4_direct.py"
    spec = importlib.util.spec_from_file_location("convert_hf_to_int4_direct", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def direct_converter():
    return _load_direct_converter()


def _unpack_from_int32(packed: torch.Tensor, num_bits: int, orig_cols: int) -> torch.Tensor:
    pack_factor = 32 // num_bits
    mask = (1 << num_bits) - 1
    shifts = torch.arange(pack_factor, device=packed.device, dtype=torch.int32) * num_bits
    lanes = (packed.unsqueeze(-1) >> shifts) & mask
    return lanes.reshape(packed.shape[0], -1)[:, :orig_cols]


@pytest.mark.unit
@pytest.mark.parametrize("mod_name", ["processor", "direct"])
def test_quantize_zero_scale_avoids_nan_symmetric_and_asymmetric(mod_name, direct_converter):
    mod = qct if mod_name == "processor" else direct_converter

    # Group 0 is all-zero (scale=0); Group 1 is non-zero (scale=0.5).
    x = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.5, -0.5]], dtype=torch.float32)
    scale = torch.tensor([[0.0, 0.5]], dtype=torch.float32)

    # Symmetric int8: zero-scale group must produce 0, non-zero group exact rounded values.
    q_sym = mod.quantize(x, scale, None, dtype=torch.int8)
    assert q_sym.dtype == torch.int8
    assert torch.equal(q_sym, torch.tensor([[0, 0, 0, 0, 2, -2, 1, -1]], dtype=torch.int8))

    # Asymmetric uint8: zero-scale group must preserve zero_point (not 0 from NaN cast).
    zp = torch.tensor([[8.0, 7.0]], dtype=torch.float32)
    q_asym = mod.quantize(x, scale, zp, dtype=torch.uint8)
    assert q_asym.dtype == torch.uint8
    assert torch.equal(q_asym, torch.tensor([[8, 8, 8, 8, 9, 5, 8, 6]], dtype=torch.uint8))

    # Degenerate non-zero values paired with zero scale must also yield 0 / zero_point without inf/NaN.
    for x_dtype, scale_dtype in [
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
    ]:
        x_deg = torch.tensor([[3.0, -2.0, 0.0, 1.0]], dtype=x_dtype)
        scale_deg = torch.tensor([[0.0]], dtype=scale_dtype)
        zp_deg = torch.tensor([[8.0]], dtype=scale_dtype)
        assert torch.equal(
            mod.quantize(x_deg, scale_deg, None, dtype=torch.int8), torch.zeros((1, 4), dtype=torch.int8)
        )
        assert torch.equal(
            mod.quantize(x_deg, scale_deg, zp_deg, dtype=torch.uint8), torch.full((1, 4), 8, dtype=torch.uint8)
        )


@pytest.mark.unit
@pytest.mark.parametrize("mod_name", ["processor", "direct"])
def test_pack_to_int32_clamps_out_of_range_lanes_without_carry(mod_name, direct_converter):
    mod = qct if mod_name == "processor" else direct_converter

    # Symmetric 4-bit valid signed range is [-8, 7] -> unsigned [0, 15].
    # Values 8, 127 (would wrap in int8 if added before widening!), -9, -128 must clamp cleanly.
    sym_vals = torch.tensor([[8, 0, -9, 0, 127, -128, 7, -8]], dtype=torch.int8)
    packed_sym = mod.pack_to_int32(sym_vals, num_bits=4, sym=True)
    unpacked_sym = _unpack_from_int32(packed_sym, num_bits=4, orig_cols=8)
    assert torch.equal(unpacked_sym, torch.tensor([[15, 8, 0, 8, 15, 0, 15, 0]], dtype=torch.int32))

    # INT32_MAX/INT32_MIN must clamp before adding offset so int32 addition does not wrap negative.
    extreme_i32 = torch.tensor([[2**31 - 1, -(2**31), 0, 7, -8, 1000, -1000, 1]], dtype=torch.int32)
    packed_extreme = mod.pack_to_int32(extreme_i32, num_bits=4, sym=True)
    assert torch.equal(
        _unpack_from_int32(packed_extreme, num_bits=4, orig_cols=8),
        torch.tensor([[15, 0, 8, 15, 0, 15, 0, 9]], dtype=torch.int32),
    )

    # Asymmetric 4-bit valid unsigned range is [0, 15]; >15 and <0 must clamp without carry.
    asym_uint8 = torch.tensor([[16, 0, 255, 1, 15, 8, 3, 20]], dtype=torch.uint8)
    packed_asym = mod.pack_to_int32(asym_uint8, num_bits=4, sym=False)
    assert torch.equal(
        _unpack_from_int32(packed_asym, num_bits=4, orig_cols=8),
        torch.tensor([[15, 0, 15, 1, 15, 8, 3, 15]], dtype=torch.int32),
    )

    asym_neg = torch.tensor([[-1, 5, -100, 16, 0, 1, 2, 3]], dtype=torch.int8)
    packed_neg = mod.pack_to_int32(asym_neg, num_bits=4, sym=False)
    assert torch.equal(
        _unpack_from_int32(packed_neg, num_bits=4, orig_cols=8),
        torch.tensor([[0, 5, 0, 15, 0, 1, 2, 3]], dtype=torch.int32),
    )


@pytest.mark.unit
@pytest.mark.parametrize("mod_name", ["processor", "direct"])
@pytest.mark.parametrize("num_bits", list(range(1, 9)))
@pytest.mark.parametrize("sym", [False, True])
def test_pack_to_int32_round_trips_all_bit_widths_including_sign_bit(mod_name, num_bits, sym, direct_converter):
    mod = qct if mod_name == "processor" else direct_converter
    pack_factor = 32 // num_bits
    max_val = (1 << num_bits) - 1
    offset = 1 << (num_bits - 1) if sym else 0
    expected_unsigned = torch.tensor(
        [
            [max_val] * pack_factor,
            [i % (max_val + 1) for i in range(pack_factor)],
        ],
        dtype=torch.int32,
    )
    input_vals = expected_unsigned - offset
    if sym and num_bits == 8:
        input_vals = input_vals.to(torch.int8)
    packed = mod.pack_to_int32(input_vals, num_bits=num_bits, sym=sym)
    assert packed.dtype == torch.int32
    assert torch.equal(_unpack_from_int32(packed, num_bits=num_bits, orig_cols=pack_factor), expected_unsigned)


@pytest.mark.unit
@pytest.mark.parametrize("mod_name", ["processor", "direct"])
@pytest.mark.parametrize("rows", [8, 10, 16])
@pytest.mark.parametrize("sym", [False, True])
def test_pack_to_int32_packed_dim_0_handles_non_contiguous_and_padding(mod_name, rows, sym, direct_converter):
    mod = qct if mod_name == "processor" else direct_converter
    # rows=16 exercises num_groups=2 with pad_len == 0 (crashes .view() on transposed non-contiguous tensor).
    # rows=10 exercises pad_len > 0; rows=8 exercises num_groups=1 with pad_len == 0.
    expected_unsigned = torch.arange(rows * 3, dtype=torch.int32).reshape(rows, 3) % 16
    vals = expected_unsigned - 8 if sym else expected_unsigned
    packed = mod.pack_to_int32(vals, num_bits=4, packed_dim=0, sym=sym)

    assert packed.is_contiguous()
    assert packed.shape == ((rows + 7) // 8, 3)
    unpacked = _unpack_from_int32(packed.transpose(0, 1).contiguous(), num_bits=4, orig_cols=rows).transpose(0, 1)
    assert torch.equal(unpacked, expected_unsigned)


@pytest.mark.unit
@pytest.mark.parametrize("mod_name", ["processor", "direct"])
def test_pack_to_int32_rejects_invalid_packed_dim(mod_name, direct_converter):
    mod = qct if mod_name == "processor" else direct_converter
    with pytest.raises(ValueError, match="packed_dim"):
        mod.pack_to_int32(torch.zeros((4, 8), dtype=torch.int8), num_bits=4, packed_dim=2)


@pytest.mark.unit
def test_quantize_params_compressed_tensors_ignore_rules_device_and_suffix(monkeypatch):
    def fake_pack_layer(weight, group_size, sym=True):
        qw = torch.zeros((weight.shape[0], weight.shape[1] // 8), dtype=torch.int32, device=weight.device)
        scale = torch.ones((weight.shape[0], weight.shape[1] // group_size), dtype=torch.float32, device=weight.device)
        zp = None if sym else torch.zeros((weight.shape[0], 1), dtype=torch.int32, device=weight.device)
        return qw, scale, zp

    def _weight():
        return torch.ones((8, 16), dtype=torch.float32)

    monkeypatch.setattr(qct, "pack_layer", fake_pack_layer)
    monkeypatch.setattr(
        qct.accelerator,
        "device",
        lambda: (_ for _ in ()).throw(AssertionError("weight_shape should use param.device")),
    )

    quant_cfg = {
        "config_groups": {"group_0": {"weights": {"group_size": 8, "symmetric": False}}},
        "ignore": [
            "model.layers.0.mlp.gate",
            "model.layers.1",
            "lm_head",
            "re:.*mlp\\.gate$",
            "model.layers.2.",
            "",
            "re:",
        ],
    }

    named_params = [
        # Must be ignored:
        ("model.layers.0.mlp.gate.weight", _weight()),
        ("model.layers.1.self_attn.q_proj.weight", _weight()),
        ("model.layers.2.self_attn.k_proj.weight", _weight()),
        ("lm_head.weight", _weight()),
        ("model.layers.5.mlp.gate.weight", _weight()),
        # Must NOT be ignored (prefix boundary collisions & anchored regex):
        ("model.layers.0.mlp.gate_proj.weight", _weight()),
        ("model.layers.0.mlp.gate_up_proj.weight", _weight()),
        ("model.layers.10.self_attn.q_proj.weight", _weight()),
        ("lm_head_extra.weight", _weight()),
        ("model.layers.5.mlp.gate_proj.weight", _weight()),
        # Inner ".weight" segment must be preserved when replacing only trailing ".weight":
        ("model.weight.layers.3.proj.weight", _weight()),
        # 1D tensor and non-.weight tensor pass through untouched:
        ("model.layers.3.norm.weight", torch.ones(16)),
        ("model.layers.3.proj.bias", torch.ones(8)),
    ]

    result = dict(qct.quantize_params_compressed_tensors(named_params, quant_cfg))

    for ignored in [
        "model.layers.0.mlp.gate.weight",
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.2.self_attn.k_proj.weight",
        "lm_head.weight",
        "model.layers.5.mlp.gate.weight",
        "model.layers.3.norm.weight",
        "model.layers.3.proj.bias",
    ]:
        assert ignored in result
        assert f"{ignored.removesuffix('.weight')}.weight_packed" not in result

    for quantized_base in [
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.gate_up_proj",
        "model.layers.10.self_attn.q_proj",
        "lm_head_extra",
        "model.layers.5.mlp.gate_proj",
        "model.weight.layers.3.proj",
    ]:
        assert f"{quantized_base}.weight" not in result
        assert f"{quantized_base}.weight_packed" in result
        assert f"{quantized_base}.weight_scale" in result
        assert f"{quantized_base}.weight_zero_point" in result
        shape_tensor = result[f"{quantized_base}.weight_shape"]
        assert shape_tensor.device == torch.device("cpu")
        assert shape_tensor.tolist() == [8, 16]

    # "ignore": None (common in serialized HF quantization_config) must not raise TypeError.
    none_ignore_cfg = {"config_groups": quant_cfg["config_groups"], "ignore": None}
    none_res = dict(qct.quantize_params_compressed_tensors([("model.proj.weight", _weight())], none_ignore_cfg))
    assert "model.proj.weight_packed" in none_res


@pytest.mark.unit
def test_convert_hf_to_int4_direct_process_file_ignore_device_and_suffix(tmp_path, monkeypatch, direct_converter):
    def fake_pack_layer(weight, group_size, sym=True):
        qw = torch.zeros((weight.shape[0], weight.shape[1] // 8), dtype=torch.int32, device=weight.device)
        scale = torch.ones((weight.shape[0], weight.shape[1] // group_size), dtype=torch.float32, device=weight.device)
        zp = None if sym else torch.zeros((weight.shape[0], 1), dtype=torch.int32, device=weight.device)
        return qw, scale, zp

    monkeypatch.setattr(direct_converter, "pack_layer", fake_pack_layer)
    monkeypatch.setattr(direct_converter.accelerator, "device_name", lambda: "cpu")
    monkeypatch.setattr(direct_converter.accelerator, "memory_allocated", lambda: 0)
    monkeypatch.setattr(
        direct_converter.accelerator,
        "device",
        lambda: (_ for _ in ()).throw(AssertionError("weight_shape should use weight.device")),
    )

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    safetensors.torch.save_file(
        {
            "model.layers.0.mlp.gate.weight": torch.ones((8, 16), dtype=torch.float32),
            "model.layers.0.mlp.gate_proj.weight": torch.ones((8, 16), dtype=torch.float32),
            "model.layers.5.mlp.gate.weight": torch.ones((8, 16), dtype=torch.float32),
            "model.weight.layers.3.proj.weight": torch.ones((8, 16), dtype=torch.float32),
        },
        in_dir / "model.safetensors",
    )

    collector = direct_converter.ConversionResult()
    direct_converter.process_file(
        str(in_dir),
        str(out_dir),
        "model.safetensors",
        group_size=8,
        is_symmetric=False,
        ignore_rules=["model.layers.0.mlp.gate", "re:.*mlp\\.gate$", "re:"],
        result_collector=collector,
    )

    saved = safetensors.torch.load_file(out_dir / "model.safetensors")
    assert "model.layers.0.mlp.gate.weight" in saved
    assert "model.layers.5.mlp.gate.weight" in saved
    assert "model.layers.0.mlp.gate_proj.weight_packed" in saved
    assert "model.layers.0.mlp.gate_proj.weight_zero_point" in saved
    assert "model.weight.layers.3.proj.weight_packed" in saved
    assert "model.weight.layers.3.proj.weight_zero_point" in saved
    assert saved["model.weight.layers.3.proj.weight_shape"].tolist() == [8, 16]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
