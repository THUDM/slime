"""CPU unit tests for FP8 quantize-on-sync (``quantize_params_fp8``).

With a block-FP8 ``--hf-checkpoint``, every weight that is FP8 in that checkpoint
must leave ``convert_to_hf`` as ``float8_e4m3fn`` plus ``weight_scale_inv``
(docs/en/advanced/low-precision.md). SGLang's FP8 parameters for those weights
otherwise receive a BF16 tensor while keeping the old block scale.

CPU stand-ins (the logic under test is unmodified): if SGLang is not installed,
``slime.backends.megatron_utils.sglang`` is replaced by a module with the same
``None`` fallbacks that file already uses for its optional UE8M0 helpers; the
Triton block-cast kernel is replaced by an equivalent torch implementation.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

NUM_GPUS = 0

# Same as tests/test_hf_to_megatron.py: in the CPU CI image (no Megatron), mount the
# source package without executing megatron_utils' runtime patch initialization.
try:
    _has_megatron = importlib.util.find_spec("megatron.core") is not None
except ModuleNotFoundError:
    _has_megatron = False
if not _has_megatron:
    _megatron_utils = types.ModuleType("slime.backends.megatron_utils")
    _megatron_utils.__path__ = [str(Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils")]
    sys.modules["slime.backends.megatron_utils"] = _megatron_utils

if importlib.util.find_spec("sglang") is None:
    _sglang_stub = types.ModuleType("slime.backends.megatron_utils.sglang")
    _sglang_stub.quant_weight_ue8m0 = None
    _sglang_stub.transform_scale_ue8m0 = None
    _sglang_stub.should_deepgemm_weight_requant_ue8m0 = None
    sys.modules.setdefault("slime.backends.megatron_utils.sglang", _sglang_stub)


def _blockwise_cast_to_fp8_torch(x, block_size=None):
    block_m, block_n = block_size or (128, 128)
    m, n = x.shape
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    padded = x.new_zeros(-(-m // block_m) * block_m, -(-n // block_n) * block_n, dtype=torch.float32)
    padded[:m, :n] = x.float()
    blocks = padded.view(padded.shape[0] // block_m, block_m, padded.shape[1] // block_n, block_n)
    scale = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-10) / fp8_max
    qweight = (blocks / scale[:, None, :, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return qweight.view_as(padded)[:m, :n].contiguous(), scale


if importlib.util.find_spec("triton") is None:
    _kernel_stub = types.ModuleType("slime.backends.megatron_utils.kernels.fp8_kernel")
    _kernel_stub.blockwise_cast_to_fp8_triton = _blockwise_cast_to_fp8_torch
    sys.modules.setdefault("slime.backends.megatron_utils.kernels.fp8_kernel", _kernel_stub)

from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf  # noqa: E402
from slime.backends.megatron_utils.megatron_to_hf.processors import quantizer_fp8  # noqa: E402

FP8 = torch.float8_e4m3fn

# quantization_config of the official FP8 releases (config.json on the Hugging Face Hub).
MINIMAX_M2_5_FP8 = {
    "activation_scheme": "dynamic",
    "fmt": "float8_e4m3fn",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
    "modules_to_not_convert": ["gate", "e_score_correction_bias", "lm_head"],
}
QWEN3_5_FP8 = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_per_tensor": False,
    "act_per_tensor": False,
    "weight_block_size": [128, 128],
}
QWEN3_NEXT_FP8 = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
}

HIDDEN = 256
ARGS = types.SimpleNamespace(
    kv_channels=64,
    hidden_size=HIDDEN,
    num_attention_heads=4,
    num_query_groups=2,
    num_layers=40,
    q_lora_rank=None,
    vocab_size=320,
    force_fp8_ue8m0_scale=False,
)
QKV_ROWS = (2 * 4 + 2 * 2) * 64  # Qwen3.5 gated attention: q + gate, k, v


@pytest.fixture(autouse=True)
def _torch_block_cast(monkeypatch):
    monkeypatch.setattr(quantizer_fp8, "blockwise_cast_to_fp8_triton", _blockwise_cast_to_fp8_torch)


def _param(*shape):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(sum(shape))) * 0.02).to(torch.bfloat16)


def _fp8_and_bf16(converted):
    names = {name for name, _ in converted}
    fp8, bf16 = set(), set()
    for name, tensor in converted:
        if not name.endswith(".weight"):
            continue
        if tensor.dtype == FP8:
            assert name.replace(".weight", ".weight_scale_inv") in names, name
            fp8.add(name)
        else:
            bf16.add(name)
    return fp8, bf16


# --- fmt spelling: "float8_e4m3fn" (official MiniMax-M2.x) is E4M3 -----------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("fmt", ["e4m3", "e4m3fn", "float8_e4m3fn"])
@pytest.mark.parametrize(
    "name, shape",
    [
        ("module.module.decoder.layers.0.self_attention.linear_qkv.weight", ((4 + 2 * 2) * 64, HIDDEN)),
        ("module.module.decoder.layers.0.mlp.experts.linear_fc1.weight3", (256, HIDDEN)),
    ],
)
def test_minimax_m2_fp8_fmt_spellings_are_quantized(fmt, name, shape):
    converted = convert_to_hf(ARGS, "minimax_m2", name, _param(*shape), dict(MINIMAX_M2_5_FP8, fmt=fmt))

    fp8, bf16 = _fp8_and_bf16(converted)
    assert fp8 and not bf16


@pytest.mark.unit
def test_minimax_m2_router_stays_bf16_with_official_config():
    converted = convert_to_hf(
        ARGS, "minimax_m2", "module.module.decoder.layers.0.mlp.router.weight", _param(8, HIDDEN), MINIMAX_M2_5_FP8
    )

    assert [(name, tensor.dtype) for name, tensor in converted] == [
        ("model.layers.0.block_sparse_moe.gate.weight", torch.bfloat16)
    ]


@pytest.mark.unit
def test_non_e4m3_fp8_fmt_is_still_rejected():
    with pytest.raises(AssertionError, match="Unsupported FP8 format"):
        convert_to_hf(
            ARGS,
            "minimax_m2",
            "module.module.decoder.layers.0.self_attention.linear_qkv.weight",
            _param((4 + 2 * 2) * 64, HIDDEN),
            dict(MINIMAX_M2_5_FP8, fmt="e5m2"),
        )


# --- VLM wrappers (qwen3_5_vl, glm5_next) name the language model `module.module.language_model.*` ---

QWEN3_5_PARAMS = [
    ("decoder.layers.0.self_attention.linear_attn.in_proj_qkv.weight", (384, HIDDEN)),
    ("decoder.layers.0.self_attention.linear_attn.in_proj_z.weight", (128, HIDDEN)),
    ("decoder.layers.0.self_attention.linear_attn.out_proj.weight", (HIDDEN, 128)),
    ("decoder.layers.3.self_attention.linear_qkv.weight", (QKV_ROWS, HIDDEN)),
    ("decoder.layers.3.self_attention.linear_proj.weight", (HIDDEN, 256)),
    ("decoder.layers.0.mlp.experts.linear_fc1.weight0", (256, HIDDEN)),
    ("decoder.layers.0.mlp.experts.linear_fc2.weight0", (HIDDEN, 128)),
    ("decoder.layers.0.mlp.shared_experts.linear_fc1.weight", (256, HIDDEN)),
    ("decoder.layers.0.mlp.shared_experts.linear_fc2.weight", (HIDDEN, 128)),
    ("decoder.layers.0.mlp.shared_experts.gate_weight", (1, HIDDEN)),
    ("decoder.layers.0.mlp.router.weight", (8, HIDDEN)),
    ("mtp.layers.0.eh_proj.weight", (HIDDEN, 2 * HIDDEN)),
    ("mtp.layers.0.transformer_layer.self_attention.linear_qkv.weight", (QKV_ROWS, HIDDEN)),
    ("mtp.layers.0.transformer_layer.mlp.experts.linear_fc1.weight0", (256, HIDDEN)),
    ("mtp.layers.0.transformer_layer.mlp.shared_experts.linear_fc2.weight", (HIDDEN, 128)),
]


@pytest.mark.unit
@pytest.mark.parametrize("rest, shape", QWEN3_5_PARAMS, ids=[rest for rest, _ in QWEN3_5_PARAMS])
def test_language_model_prefix_is_quantized_like_the_text_model(rest, shape):
    param = _param(*shape)
    text = convert_to_hf(ARGS, "qwen3_5", "module.module." + rest, param, QWEN3_5_FP8)
    wrapped = convert_to_hf(ARGS, "qwen3_5", "module.module.language_model." + rest, param, QWEN3_5_FP8)

    assert [(name, tensor.dtype) for name, tensor in wrapped] == [(name, tensor.dtype) for name, tensor in text]


@pytest.mark.unit
def test_language_model_prefix_quantizes_decoder_linears():
    converted = convert_to_hf(
        ARGS,
        "qwen3_5",
        "module.module.language_model.decoder.layers.3.self_attention.linear_qkv.weight",
        _param(QKV_ROWS, HIDDEN),
        QWEN3_5_FP8,
    )

    fp8, bf16 = _fp8_and_bf16(converted)
    assert fp8 == {f"model.language_model.layers.3.self_attn.{p}_proj.weight" for p in "qkv"}
    assert not bf16


# --- GDN projections missing from the allow-list ----------------------------------------------------


@pytest.mark.unit
def test_qwen3_next_in_proj_qkvz_is_quantized_and_in_proj_ba_is_not():
    qkvz = convert_to_hf(
        ARGS,
        "qwen3_next",
        "module.module.decoder.layers.0.self_attention.linear_attn.in_proj_qkvz.weight",
        _param(768, HIDDEN),
        QWEN3_NEXT_FP8,
    )
    ba = convert_to_hf(
        ARGS,
        "qwen3_next",
        "module.module.decoder.layers.0.self_attention.linear_attn.in_proj_ba.weight",
        _param(32, HIDDEN),
        QWEN3_NEXT_FP8,
    )

    assert _fp8_and_bf16(qkvz) == ({"model.layers.0.linear_attn.in_proj_qkvz.weight"}, set())
    assert _fp8_and_bf16(ba) == (set(), {"model.layers.0.linear_attn.in_proj_ba.weight"})


def _native_in_proj():
    # --qwen-gdn-implementation megatron: one fused in_proj, split as q, k, v, z, beta, alpha.
    param = _param(128 * 4 + 16 * 2, HIDDEN)
    param.partition_sections = (128, 128, 128, 128, 16, 16)
    return param


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["module.module.", "module.module.language_model."])
def test_native_qwen3_5_gdn_projections_match_the_checkpoint(prefix):
    layer = "model.language_model.layers.0.linear_attn"
    in_proj = convert_to_hf(
        ARGS, "qwen3_5", prefix + "decoder.layers.0.self_attention.in_proj.weight", _native_in_proj(), QWEN3_5_FP8
    )
    out_proj = convert_to_hf(
        ARGS, "qwen3_5", prefix + "decoder.layers.0.self_attention.out_proj.weight", _param(HIDDEN, 128), QWEN3_5_FP8
    )

    # Official Qwen3.5 FP8 checkpoints store in_proj_qkv / in_proj_z / out_proj as FP8 and
    # in_proj_b / in_proj_a as BF16 (as tools/convert_hf_to_fp8.py does).
    assert _fp8_and_bf16(in_proj) == (
        {f"{layer}.in_proj_qkv.weight", f"{layer}.in_proj_z.weight"},
        {f"{layer}.in_proj_b.weight", f"{layer}.in_proj_a.weight"},
    )
    assert _fp8_and_bf16(out_proj) == ({f"{layer}.out_proj.weight"}, set())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
