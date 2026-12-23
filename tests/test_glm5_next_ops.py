import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from slime.utils.model_config import sglang_model_config_overrides
from slime_plugins.models.glm5_next import ascend_kda, ascend_moe, parity
from slime_plugins.models.glm5_next.ascend_dsa import _paged_attention, _pool_indices
from slime_plugins.models.glm5_next.ascend_sparse import compact_sparse_indices
from slime_plugins.models.glm5_next.ops import mhc_post, mhc_pre, pooled_indexer_topk

NUM_GPUS = 0


@pytest.mark.parametrize("safe_gate,expected", [(True, -5.0), (False, None)])
def test_legacy_kda_gate_config(tmp_path, safe_gate, expected):
    config = {
        "model_type": "glm5_next",
        "text_config": {"linear_attn_config": {"safe_gate": safe_gate, "num_heads": 64}},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    explicit = {"text_config": {"swiglu_limit": 10}, "max_position_embeddings": 2048}
    result = json.loads(sglang_model_config_overrides(tmp_path, json.dumps(explicit)))
    assert result["text_config"]["linear_attn_config"] == {
        "safe_gate": safe_gate,
        "num_heads": 64,
        "gate_lower_bound": expected,
    }
    assert result["text_config"]["swiglu_limit"] == 10
    assert result["max_position_embeddings"] == 2048


@pytest.mark.parametrize("lower_bound", [-3.0, None])
def test_explicit_kda_gate_config_takes_precedence(tmp_path, lower_bound):
    config = {"model_type": "glm5_next", "text_config": {"linear_attn_config": {"safe_gate": True}}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    explicit = json.dumps({"text_config": {"linear_attn_config": {"gate_lower_bound": lower_bound}}})
    assert sglang_model_config_overrides(tmp_path, explicit) == explicit


def test_other_models_keep_server_overrides(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    explicit = '{"max_position_embeddings": 2048}'
    assert sglang_model_config_overrides(tmp_path, explicit) == explicit


@pytest.mark.parametrize("lengths,topk", [([1, 2, 3, 4, 5], 4), ([11, 7], 4), ([131, 19], 4), ([2053, 11], 2048)])
def test_pooling_preserves_causality_and_packed_boundaries(lengths, topk):
    # Increasing positive keys select the most recent full pools. Cover tails,
    # query chunk boundaries, and selection beyond the real 2048-token budget.
    n = sum(lengths)
    q = torch.ones(n, 1, 1)
    k = torch.arange(n, dtype=torch.float32)[:, None]
    boundaries = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    result = pooled_indexer_topk(q, k, torch.ones(n, 1), torch.zeros(n, 1), torch.zeros(4, 1), boundaries, topk, 4)
    start = 0
    for length in lengths:
        for position in range(length):
            complete_end = ((position + 1) // 4) * 4
            expected = set(range(start + max(0, complete_end - topk), start + position + 1))
            actual = result[start + position, 0]
            actual = actual[actual >= 0].tolist()
            assert len(actual) == len(set(actual))
            assert set(actual) == expected
        start += length


def test_learned_pool_gate_changes_selected_pool():
    q = torch.ones(8, 1, 1)
    k = torch.tensor([1, 1, 1, 20, 6, 6, 6, 6], dtype=torch.float32)[:, None]
    gates = torch.tensor([0, 0, 0, 30, 0, 0, 0, 0], dtype=torch.float32)[:, None]
    result = pooled_indexer_topk(q, k, torch.ones(8, 1), gates, torch.zeros(4, 1), torch.tensor([0, 8]), 4, 4)
    assert set(result[-1, 0, :4].tolist()) == {0, 1, 2, 3}


@pytest.mark.parametrize("cp_size", [2, 4])
def test_pooling_cp_selects_global_causal_keys(cp_size):
    # Each contiguous CP interval can cross a packed-sequence boundary or
    # begin/end inside a compression pool. It must retain global key indices.
    cu = torch.tensor([0, 131, 224])
    q = torch.ones(224, 1, 1)
    k = torch.arange(224, dtype=torch.float32)[:, None]
    weights, gates, ape = torch.ones(224, 1), torch.zeros(224, 1), torch.zeros(4, 1)
    full = pooled_indexer_topk(q, k, weights, gates, ape, cu, 16, 4)
    for rank in range(cp_size):
        first, last = rank * 224 // cp_size, (rank + 1) * 224 // cp_size
        actual = pooled_indexer_topk(q[first:last], k, weights[first:last], gates, ape, cu, 16, 4, query_start=first)
        torch.testing.assert_close(actual, full[first:last], rtol=0, atol=0)


def test_mhc_zero_mapping_and_backward():
    torch.manual_seed(42)
    x = torch.randn(3, 1, 16, requires_grad=True)
    weight = torch.zeros(24, 16, requires_grad=True)
    scale = torch.full((3,), 0.01, requires_grad=True)
    bias = torch.zeros(24, requires_grad=True)
    y, post, residual = mhc_pre(x, weight, scale, bias, 4, 1e-5, 1e-6, 20)
    expected = (x.reshape(3, 1, 4, 4) * (0.5 + 1e-6)).sum(-2)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(post, torch.ones_like(post))
    torch.testing.assert_close(residual.sum(-1), torch.ones(3, 1, 4), atol=2e-6, rtol=0)
    output = mhc_post(y, x, post, residual)
    output.square().mean().backward()
    for parameter in (x, weight, scale, bias):
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    assert weight.grad.abs().sum() > 0


def test_mhc_post_uses_source_to_destination_mixing():
    x = torch.tensor([[[2.0, 5.0, 7.0]]])
    mix = torch.tensor([[[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]]])
    result = mhc_post(torch.zeros(1, 1, 1), x, torch.zeros(1, 1, 3), mix)
    torch.testing.assert_close(result, torch.tensor([[[7.0, 2.0, 5.0]]]))


def test_mhc_backward_matches_numerical_derivatives():
    torch.manual_seed(81)
    tensors = (
        torch.randn(3, 1, 32, dtype=torch.float64),
        torch.randn(24, 32, dtype=torch.float64) * 0.2,
        torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
        torch.randn(24, dtype=torch.float64) * 0.2,
    )

    def forward(x, weight, scale, bias):
        x, weight, scale, bias = (t.float() for t in (x, weight, scale, bias))
        y, post, residual = mhc_pre(x, weight, scale, bias, 4, 1e-5, 1e-6, 20)
        return mhc_post(y.sin(), x, post, residual)

    # The projection intentionally computes in FP32, so finite differences need
    # a larger perturbation than gradcheck's FP64 default to exceed roundoff.
    assert torch.autograd.gradcheck(
        forward, tuple(t.requires_grad_() for t in tensors), eps=1e-3, atol=5e-4, rtol=0.01, fast_mode=True
    )


def test_serving_value_preserves_bits_and_native_gradient():
    actor = torch.tensor([2.0**24, -1.0], requires_grad=True)
    rollout = torch.tensor([0.25, -0.0], requires_grad=True)
    output = parity.serving_value(actor.square(), rollout)
    assert torch.equal(output.view(torch.int32), rollout.view(torch.int32))
    output.sum().backward()
    torch.testing.assert_close(actor.grad, 2 * actor)
    assert rollout.grad is None
    with pytest.raises(ValueError, match="matching"):
        parity.serving_value(actor, rollout.half())


def test_checkpoint_values_are_private_and_consumed_once():
    cache = {}
    with torch.no_grad():
        initial = parity.replay_value(cache, "kda", (1,), lambda: torch.tensor([3.0]))
        initial.zero_()
    reused = parity.replay_value(cache, "kda", (1,), lambda: pytest.fail("recomputed"))
    assert reused.item() == 3.0
    assert not cache
    assert parity.replay_value(cache, "kda", (1,), lambda: torch.tensor(5)).item() == 5
    with torch.no_grad():
        parity.replay_value(cache, "kda", (1,), lambda: torch.tensor(1))
    with pytest.raises(ValueError, match="changed"):
        parity.replay_value(cache, "kda", (2,), lambda: torch.tensor(2))


def test_packed_visual_tokens_exclude_generated_ids_and_padding():
    ids = torch.tensor([8, 7, 7, 7, 2, 7, 7])
    packed = SimpleNamespace(cu_seqlens_q_cpu=[0, 3, 6, 7])
    prompt = parity.prompt_mask(ids, packed, [2, 1])
    assert (prompt & (ids == 7)).nonzero().flatten().tolist() == [1, 3]
    with pytest.raises(ValueError, match="Prompt length"):
        parity.prompt_mask(ids, packed, [2, 4])
    with pytest.raises(ValueError, match="offsets"):
        parity.packed_boundaries(torch.tensor([0, 4, 3, 7]), ids.numel())


@pytest.mark.parametrize("chunk_size", [-1, 2])
def test_select_scores_retains_sampled_token_and_training_gradient(monkeypatch, chunk_size):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops",
        SimpleNamespace(npu_log_softmax_batch_invariant=lambda x, dim, _half_to_float: x.log_softmax(dim)),
    )
    x = torch.tensor([[1.0, 0.0, 2.0], [0.1, -1.0, 2.0], [0.0, 1.0, 3.0]], requires_grad=True)
    tokens = torch.tensor([2, 0, 1])
    keep = torch.tensor([[True, False, False], [False, True, True], [False, False, False]])
    target = tokens[:, None]
    allowed = keep.clone().scatter_(1, target, True)
    score = x.masked_fill(~allowed, -torch.inf).log_softmax(1).gather(1, target)
    # Simulate a numerical discrepancy in the training forward only.
    output = parity.selected_logprobs(score + 1, x, tokens, keep, chunk_size)
    torch.testing.assert_close(output, score, rtol=0, atol=0)
    assert not keep.gather(1, target).any()
    torch.testing.assert_close(
        torch.autograd.grad(output.sum(), x, retain_graph=True)[0], torch.autograd.grad(score.sum(), x)[0]
    )


def test_short_convolution_resets_at_document_boundaries():
    x = torch.randn(1, 9, 6, requires_grad=True)
    w = torch.randn(6, 1, 4, requires_grad=True)
    output = ascend_kda.short_conv(x, w, [0, 2, 2, 9])
    expected = []
    for doc in x.split([2, 7], dim=1):
        z = F.conv1d(doc.transpose(1, 2), w, groups=6, padding=3)
        expected.append(F.silu(z[:, :, : doc.shape[1]]).transpose(1, 2))
    expected = torch.cat(expected, dim=1)
    torch.testing.assert_close(output, expected)
    dy = torch.randn_like(output)
    torch.testing.assert_close(torch.autograd.grad(output, (x, w), dy), torch.autograd.grad(expected, (x, w), dy))


def test_grouped_kda_backward_keeps_sequences_and_head_order(monkeypatch):
    calls = []

    def head_grads(q, k, v, gate, beta, a_log, bias, dy, bounds, lower_bound):
        calls.append((dy.shape[1:3], bounds))
        return (dy, 2 * dy, 3 * dy, 4 * dy, dy.sum(-1), dy.sum((0, 1, 3)), dy.sum((0, 1)))

    monkeypatch.setattr(ascend_kda, "_head_gradients", head_grads)
    shape = (1, 7, 6, 4)
    tensors = [torch.randn(s, requires_grad=True) for s in [shape] * 4 + [shape[:-1], (6,), (6, 4)]]
    out = ascend_kda._KDA.apply(torch.zeros(shape), *tensors, (0, 3, 7), -5.0)
    dy = torch.randn_like(out)
    out.backward(dy)
    assert calls == [((7, 4), (0, 3, 7)), ((7, 2), (0, 3, 7))]
    expected = [dy, 2 * dy, 3 * dy, 4 * dy, dy.sum(-1), dy.sum((0, 1, 3)), dy.sum((0, 1))]
    torch.testing.assert_close([t.grad for t in tensors], expected)


def test_packed_pool_tails_and_local_page_indices(monkeypatch):
    # Neither document has a complete pool. Include an empty middle document.
    lengths = (0, 2, 2, 5)
    q = torch.zeros(5, 1, 128, dtype=torch.bfloat16)
    indices = _pool_indices(q, q[:, 0], None, None, None, lengths, topk=4, pool_size=4)
    assert indices[4, 0, 4:7].tolist() == [2, 3, 4]
    indices[2, 0, :3] = torch.tensor([1, 2, 5])  # Out-of-document, duplicate, out-of-range.
    seen = []

    def attend(**kwargs):
        seen.append(kwargs["sparse_indices"][:, 0, :3].tolist())
        return kwargs["query"], None, None

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_sparse_flash_attention=attend))
    _paged_attention(q, q, indices, 1, lengths, 7)
    assert seen == [[[0, -1, -1], [0, 1, -1]], [[0, 0, -1], [0, 1, -1], [0, 1, 2]]]
    assert compact_sparse_indices(torch.tensor([5, 1, -1, 0, 1]), 3).tolist() == [1, 0, 1, -1, -1]


def test_shared_expert_is_added_once_or_sharded_by_gate_and_up():
    up, down = torch.randn(16, 3), torch.randn(3, 8)
    shared = SimpleNamespace(linear_fc1=SimpleNamespace(weight=up), linear_fc2=SimpleNamespace(weight=down))
    x = torch.randn(5, 3)

    def evaluate(pair):
        proj, out = pair
        gate, value = F.linear(x, proj).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * value, out)

    for replicated in (True, False):
        shards = [ascend_moe._shared_weights(shared, rank, 4, replicated) for rank in range(4)]
        total = sum(evaluate(shard) for shard in shards if shard is not None)
        torch.testing.assert_close(total, evaluate((up, down)))


def test_gated_norm_keeps_input_and_fp32_derivative(monkeypatch):
    def kernel(x, gate, weight, bias, *, activation, eps, out_dtype, is_rms_norm):
        assert out_dtype == x.dtype and is_rms_norm and activation == "sigmoid"
        inv_rms = torch.rsqrt(x.square().mean(-1) + eps)
        return x * inv_rms[:, None] * weight * gate.sigmoid(), None, inv_rms, None

    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.attention.fla.fused_norm_gate",
        SimpleNamespace(layer_norm_gated_fwd=kernel),
    )
    x, gate = (torch.randn(6, 8, requires_grad=True) for _ in range(2))
    original = x.detach().clone()
    weight = torch.randn(8, requires_grad=True)
    output = ascend_kda._GatedRMSNorm.apply(x, gate, weight, 1e-5)
    assert torch.equal(x, original)
    expected = F.rms_norm(x, (8,), weight, eps=1e-5) * gate.sigmoid()
    torch.testing.assert_close(output, expected)
    dy = torch.randn_like(output)
    inputs = (x, gate, weight)
    torch.testing.assert_close(torch.autograd.grad(output, inputs, dy), torch.autograd.grad(expected, inputs, dy))


def test_mhc_layout_preserves_off_diagonal_gradients(monkeypatch):
    from slime_plugins.models.glm5_next import ascend_mhc

    class SdkFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x.sum(-2), x.sum(-1), (x @ x.transpose(-1, -2)).flatten(-2)

        @staticmethod
        def backward(ctx, dy, dpost, dresidual):
            (x,) = ctx.saved_tensors
            assert dresidual.shape == (1, 3, 4, 4) and dresidual.is_contiguous()
            return dy.unsqueeze(-2) + dpost.unsqueeze(-1) + (dresidual + dresidual.transpose(-1, -2)) @ x

    monkeypatch.setattr(ascend_mhc, "import_module", lambda name: SimpleNamespace(MhcPreSinkhornFunction=SdkFunction))
    x = torch.randn(1, 3, 4, 8, requires_grad=True)
    dy = torch.randn(1, 3, 4, 4)
    residual = ascend_mhc._mhc_pre_autograd(SdkFunction).apply(x)[2]
    expected = x @ x.transpose(-1, -2)
    torch.testing.assert_close(
        torch.autograd.grad(residual, x, dy.flatten(-2))[0],
        torch.autograd.grad(expected, x, dy)[0],
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
