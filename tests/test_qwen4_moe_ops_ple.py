"""CPU unit tests for the pure-torch Qwen4 MoE plugin components."""

from types import SimpleNamespace

import torch

from slime_plugins.models.qwen4_moe.ops import Qwen4GatedResidual, Qwen4RMSNorm
from slime_plugins.models.qwen4_moe.ple import (
    Qwen4NGramEmbedding,
    Qwen4PLELayer,
    get_current_input_ids,
    set_current_input_ids,
)

NUM_GPUS = 0


def make_ple_config():
    return SimpleNamespace(
        hidden_size=8,
        hc_count=4,
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        vocab_size=64,
        ngram_vocab_size_base=50,
        make_ngram_vocab_size_divisible_by=8,
        seed=42,
        eos_token_id=63,
        dtype="float32",
        rms_norm_eps=1e-6,
    )


def test_grouped_rmsnorm_matches_reference():
    torch.manual_seed(0)
    norm = Qwen4RMSNorm(8, group_size=4, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(8) * 0.1)
    x = torch.randn(2, 3, 8)
    out = norm(x)
    xf = x.reshape(2, 3, 2, 4)
    ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    ref = (ref.flatten(-2) * (1.0 + norm.weight)).to(x.dtype)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)


def test_gated_residual_backward_finite():
    torch.manual_seed(0)
    hidden, streams, lowrank = 8, 4, 4
    module = Qwen4GatedResidual(hidden, streams, lowrank, 1e-6)
    x = torch.randn(5, 1, streams * hidden, requires_grad=True)
    out = module(x)
    if isinstance(out, tuple):
        out = out[0]
        assert out.shape == (5, 1, hidden)
    else:
        assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_ngram_table_is_cpu_frozen_and_marked_for_hf_reload():
    cfg = make_ple_config()
    emb = Qwen4NGramEmbedding(cfg, embedding_dim=cfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    weight = emb.ngram_embedding.weight
    assert weight.device.type == "cpu"
    assert not weight.requires_grad
    assert getattr(weight, "_slime_reload_from_hf", False)
    emb.to("meta")  # overridden _apply keeps the CPU table untouched
    assert emb.ngram_embedding.weight.device.type == "cpu"


def test_shift_right_ignore_eos_resets_after_eos():
    cfg = make_ple_config()
    emb = Qwen4NGramEmbedding(cfg, embedding_dim=cfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    ids = torch.tensor([1, 2, 63, 4, 5])
    shifted = emb._shift_right_ignore_eos(ids, 1)
    # Position 0 and the position right after EOS (index 3) start a new segment.
    assert shifted.tolist() == [63, 1, 2, 63, 4]


def test_ple_packed_forward_matches_per_document_forward():
    torch.manual_seed(0)
    cfg = make_ple_config()
    ple = Qwen4PLELayer(cfg, layer_idx=1, ple_layer_index=0).eval()
    hidden = torch.randn(1, 6, cfg.hidden_size * cfg.hc_count)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    with torch.no_grad():
        packed = ple(hidden, ids, cu_seqlens)
        first = ple(hidden[:, :3], ids[:, :3], None)
        second = ple(hidden[:, 3:], ids[:, 3:], None)
    assert torch.allclose(packed, torch.cat([first, second], dim=1), atol=1e-6, rtol=1e-5)


def test_current_input_ids_accessors():
    ids = torch.tensor([[1, 2, 3]])
    set_current_input_ids(ids)
    assert get_current_input_ids() is ids
    set_current_input_ids(None)
    assert get_current_input_ids() is None


def test_ple_matches_hf_reference_when_available():
    try:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer
    except Exception:
        import pytest

        pytest.skip("transformers Qwen4 MoE classes unavailable")
    torch.manual_seed(0)
    cfg = Qwen4MoeTextConfig(
        hidden_size=8,
        hc_count=4,
        ple_embed_dim=16,
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=50,
        make_ngram_vocab_size_divisible_by=8,
        vocab_size=64,
        rms_norm_eps=1e-6,
        seed=42,
        eos_token_id=63,
    )
    ref = Qwen4MoeTextPLELayer(cfg, layer_idx=1, ple_layer_index=0).eval()
    ours = Qwen4PLELayer(cfg, layer_idx=1, ple_layer_index=0).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    ids = torch.tensor([[1, 2, 3, 63, 5, 6, 7, 8]])
    hidden = torch.randn(1, ids.shape[1], cfg.hidden_size * cfg.hc_count)
    with torch.no_grad():
        ref_out = ref(hidden, ids, cache=None)
        our_out = ours(hidden, ids)
    assert torch.allclose(ref_out, our_out, atol=1e-6, rtol=1e-5)
