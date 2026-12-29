"""Equation-level and distributed integration checks for arXiv:2609.20807."""

from argparse import Namespace

import _cp_dist_helpers
import numpy as np
import pytest
import torch

from slime.utils.ppo_utils import calculate_ragged_log_probs
from slime.utils.score_centering import (
    get_score_centering_is_config,
    importance_weights,
    score_centering_correction,
    score_centering_request,
    validate_sampler_topk,
    validate_score_centering_args,
)
from slime.utils.types import Sample

NUM_GPUS = 0


def args(mode="none", **overrides):
    values = dict(
        rollout_data_transport="object-store",
        pg_loss_type=None,
        use_score_centering=True,
        score_centering_top_k=3,
        use_tis=mode != "none",
        tis_clip_low=0.5 if mode == "mis" else 0.0,
        tis_clip=5.0 if mode == "mis" else 2.0,
        custom_tis_function_path="slime.backends.megatron_utils.loss.icepop_function" if mode == "mis" else None,
        rollout_temperature=0.8,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        allgather_cp=False,
        log_probs_chunk_size=2,
        entropy_coef=0.0,
        use_kl_loss=False,
        use_centered_local_kl=False,
        kl_loss_coef=0.0,
        kl_coef=0.0,
        ref_update_interval=None,
        use_rollout_logprobs=False,
        loss_type="policy_loss",
        advantage_estimator="grpo",
        opd_full_vocab=False,
        opd_teacher_top_k=0,
        use_opsm=False,
        eps_clip=0.2,
        eps_clip_high=0.2,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False,
        use_unbiased_kl=False,
    )
    return Namespace(**(values | overrides))


def dense_reference(logits, ids, q_head, targets, sampled_q, advantage, mode, temperature=1.0, low=None, high=None):
    """Explicitly reconstruct every tail token, then sum weighted scores over V."""
    logp = (logits.float() / temperature).log_softmax(-1)
    with torch.no_grad():
        p = logp.exp()
        rho = (1 - q_head.exp().sum(-1)).clamp_min(1e-6) / (1 - p.gather(-1, ids).sum(-1)).clamp_min(1e-6)
        q = p * rho[:, None]
        q.scatter_(-1, ids, q_head.exp())

        # Independent weight implementation for the oracle.
        def weight(r):
            if mode == "none":
                return torch.ones_like(r)
            if mode == "tis":
                return torch.maximum(
                    torch.minimum(r, torch.tensor(2.0 if high is None else high)),
                    torch.tensor(0.0 if low is None else low),
                )
            return torch.where((r >= (0.5 if low is None else low)) & (r <= (5 if high is None else high)), r, 0)

        coeff = q * weight(p / q)
        w = weight((logp.gather(-1, targets[:, None]).squeeze(-1) - sampled_q).exp())
    return -advantage * (w * logp.gather(-1, targets[:, None]).squeeze(-1) - (coeff * logp).sum(-1))


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
def test_topk_gradient_matches_full_reconstructed_distribution(mode):
    torch.manual_seed(71)
    logits = (torch.randn(5, 11) * 2).requires_grad_()
    q = (torch.randn(5, 11) * 2).log_softmax(-1).requires_grad_()
    q_head, ids = q.topk(3)
    targets = torch.tensor([0, 7, 2, 10, 4])  # includes actions outside the head
    adv = torch.tensor([1.0, -2.0, 0.5, 0.0, -1.0])
    logp = logits.log_softmax(-1)
    correction, _, _ = score_centering_correction(logp.gather(-1, ids), q_head, mode=mode)
    sampled = logp.gather(-1, targets[:, None]).squeeze(-1)
    sampled_q = q.gather(-1, targets[:, None]).squeeze(-1)
    w = importance_weights((sampled - sampled_q).exp(), mode).detach()
    loss = (-adv * (w * sampled - correction)).sum()
    ref = dense_reference(logits, ids, q_head, targets, sampled_q, adv, mode).sum()
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits)[0], torch.autograd.grad(ref, logits)[0], atol=2e-6, rtol=2e-6
    )
    assert torch.autograd.grad(loss, q, allow_unused=True)[0] is None


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
def test_constant_reward_has_zero_expected_gradient(mode):
    # Full vocabulary head: expectation over all sampled actions cancels drift.
    logits = torch.tensor([1.0, -1.0, 0.2, 2.0], requires_grad=True)
    q = torch.tensor([0.15, 0.55, 0.25, 0.05])
    logp = logits.log_softmax(-1)
    correction, _, _ = score_centering_correction(logp[None], q.log()[None], mode=mode)
    w = importance_weights((logp - q.log()).exp(), mode).detach()
    expected_loss = (q * (-w * logp + correction)).sum()
    torch.testing.assert_close(
        torch.autograd.grad(expected_loss, logits)[0], torch.zeros_like(logits), atol=2e-7, rtol=0
    )


def test_on_policy_correction_zero_and_tiny_tails_finite():
    p = torch.tensor([[0.0, -90.0, -95.0]], requires_grad=True)
    correction, _, _ = score_centering_correction(p, p.detach())
    assert correction.item() == 0
    correction, _, _ = score_centering_correction(p, torch.tensor([[-0.01, -8.0, -9.0]]), mode="tis")
    correction.sum().backward()
    assert torch.isfinite(correction).all() and torch.isfinite(p.grad).all()


def make_batch():
    torch.manual_seed(8)
    total, response = [8, 8], [3, 2]
    q = [torch.randn(r, 12).log_softmax(-1) for r in response]
    heads = [x.topk(3) for x in q]
    tokens = [torch.randint(0, 12, (t,)) for t in total]
    return dict(
        total_lengths=total,
        response_lengths=response,
        unconcat_tokens=tokens,
        loss_masks=[torch.tensor([1, 0, 1]), torch.tensor([1, 1])],
        rollout_mask_sums=[torch.tensor(2), torch.tensor(2)],
        rollout_topk_token_ids=[x.indices for x in heads],
        rollout_topk_log_probs=[x.values for x in heads],
        rollout_log_probs=[
            x.gather(-1, t[-r:, None]).squeeze(-1) for x, t, r in zip(q, tokens, response, strict=True)
        ],
        advantages=[torch.tensor([1.0, -3.0, -1.0]), torch.tensor([2.0, -0.5])],
    )


def centered_local_kl_batch(sampler_probs, reference_log_probs, advantage):
    """Enumerate sampler actions as masked response rows in one shared context."""
    vocab_size = sampler_probs.numel()
    actions = torch.arange(vocab_size, dtype=torch.long)
    targets = torch.cat([actions, actions[-1:]])
    response_length = targets.numel()
    return dict(
        total_lengths=[response_length + 1],
        response_lengths=[response_length],
        unconcat_tokens=[torch.cat([torch.zeros(1, dtype=torch.long), targets])],
        loss_masks=[torch.cat([sampler_probs, sampler_probs.new_zeros(1)])],
        rollout_mask_sums=[sampler_probs.new_tensor(1.0)],
        rollout_topk_token_ids=[actions.expand(response_length, vocab_size)],
        rollout_topk_log_probs=[sampler_probs.log().expand(response_length, vocab_size)],
        rollout_log_probs=[sampler_probs.log().gather(0, targets)],
        ref_log_probs=[reference_log_probs.gather(0, targets)],
        advantages=[
            torch.cat([sampler_probs.new_full((vocab_size,), advantage), sampler_probs.new_tensor([1000.0])])
        ],
    )


def centered_local_kl_args(**overrides):
    config = dict(
        use_centered_local_kl=True,
        kl_loss_coef=0.2,
        kl_coef=0.0,
        use_kl_loss=False,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        use_tis=False,
        entropy_coef=0.0,
    )
    return args(**(config | overrides))


def test_centered_local_kl_gradient_matches_no_baseline_oracle_and_masks(monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    sampler_probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    reference_log_probs = torch.tensor([-0.8, 1.2, 0.3, -0.2]).log_softmax(-1)
    policy_logits = torch.tensor([0.8, -0.4, 1.1, 0.0], requires_grad=True)
    masked_logits = torch.tensor([-1.2, 2.1, -0.4, 0.3], requires_grad=True)
    batch = centered_local_kl_batch(sampler_probs, reference_log_probs, advantage=0.7)
    vocab_size = sampler_probs.numel()
    logits = torch.cat(
        [policy_logits.view(1, 1, vocab_size).expand(1, vocab_size, vocab_size), masked_logits.view(1, 1, vocab_size)],
        dim=1,
    )
    a = centered_local_kl_args(kl_loss_coef=0.37, score_centering_top_k=vocab_size)
    validate_score_centering_args(a)
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )

    loss, metrics = policy_loss_function(a, batch, logits, reducer)
    log_q = policy_logits.log_softmax(-1)
    delta = log_q.detach() - reference_log_probs
    centered_log_q = log_q - (sampler_probs * log_q).sum()
    score_coefficient = (0.7 - a.kl_loss_coef * delta).detach()
    oracle = -(sampler_probs * score_coefficient * centered_log_q).sum()
    actual_grad, masked_grad = torch.autograd.grad(loss, (policy_logits, masked_logits))
    expected_grad = torch.autograd.grad(oracle, policy_logits)[0]

    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(masked_grad, torch.zeros_like(masked_grad), atol=0, rtol=0)
    expected_mean_coefficient = 0.7 - a.kl_loss_coef * (sampler_probs * delta).sum()
    assert metrics["centered_local_kl_reward"].item() == pytest.approx(0.7)
    assert metrics["centered_local_kl_penalty"].item() == pytest.approx(
        (a.kl_loss_coef * (sampler_probs * delta).sum()).item(), abs=1e-7
    )
    assert metrics["centered_local_kl_coefficient"].item() == pytest.approx(expected_mean_coefficient.item())
    assert abs(expected_mean_coefficient.item() - 0.7) > 1e-3


def test_centered_local_kl_lambda_zero_matches_score_centering(monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    sampler_probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    reference_log_probs = torch.tensor([-0.8, 1.2, 0.3, -0.2]).log_softmax(-1)
    batch = centered_local_kl_batch(sampler_probs, reference_log_probs, advantage=0.7)
    vocab_size = sampler_probs.numel()
    policy_logits = torch.tensor([0.8, -0.4, 1.1, 0.0], requires_grad=True)
    masked_logits = torch.tensor([-1.2, 2.1, -0.4, 0.3], requires_grad=True)
    logits = torch.cat(
        [policy_logits.view(1, 1, vocab_size).expand(1, vocab_size, vocab_size), masked_logits.view(1, 1, vocab_size)],
        dim=1,
    )
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    base_args = args(rollout_temperature=1.0, score_centering_top_k=vocab_size)
    local_args = centered_local_kl_args(kl_loss_coef=0.0, score_centering_top_k=vocab_size)
    validate_score_centering_args(local_args)

    base_loss, _ = policy_loss_function(base_args, batch, logits, reducer)
    local_loss, _ = policy_loss_function(local_args, batch, logits, reducer)
    base_grad = torch.autograd.grad(base_loss, logits, retain_graph=True)[0]
    local_grad = torch.autograd.grad(local_loss, logits)[0]
    torch.testing.assert_close(local_loss, base_loss, atol=0, rtol=0)
    torch.testing.assert_close(local_grad, base_grad, atol=0, rtol=0)


def test_centered_local_kl_q_equals_reference_matches_score_centering(monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    sampler_probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    policy_logits = torch.tensor([0.8, -0.4, 1.1, 0.0], requires_grad=True)
    reference_log_probs = policy_logits.detach().log_softmax(-1)
    batch = centered_local_kl_batch(sampler_probs, reference_log_probs, advantage=0.7)
    vocab_size = sampler_probs.numel()
    masked_logits = torch.tensor([-1.2, 2.1, -0.4, 0.3], requires_grad=True)
    logits = torch.cat(
        [policy_logits.view(1, 1, vocab_size).expand(1, vocab_size, vocab_size), masked_logits.view(1, 1, vocab_size)],
        dim=1,
    )
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    base_args = args(rollout_temperature=1.0, score_centering_top_k=vocab_size)
    local_args = centered_local_kl_args(kl_loss_coef=0.7, score_centering_top_k=vocab_size)
    validate_score_centering_args(local_args)

    base_loss, _ = policy_loss_function(base_args, batch, logits, reducer)
    local_loss, metrics = policy_loss_function(local_args, batch, logits, reducer)
    base_grad = torch.autograd.grad(base_loss, logits, retain_graph=True)[0]
    local_grad = torch.autograd.grad(local_loss, logits)[0]
    torch.testing.assert_close(local_loss, base_loss, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(local_grad, base_grad, atol=2e-6, rtol=2e-6)
    assert metrics["centered_local_kl_delta"].item() == pytest.approx(0.0, abs=1e-7)


def test_centered_local_kl_is_opt_in_and_accepts_valid_configuration():
    default = args()
    assert default.use_centered_local_kl is False
    assert default.kl_loss_coef == 0.0
    assert default.kl_coef == 0.0
    validate_score_centering_args(default)
    validate_score_centering_args(centered_local_kl_args())


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_score_centering": False},
        {"use_kl_loss": True},
        {"kl_coef": 0.01},
        {"kl_loss_coef": -0.01},
        {"kl_loss_coef": float("nan")},
        {"rollout_temperature": 0.8},
        {"rollout_top_p": 0.9},
        {"use_tis": True},
        {"use_routing_replay": True},
        {"entropy_coef": 0.01},
        {"compute_advantages_and_returns": False},
        {"ref_update_interval": 2},
    ],
)
def test_centered_local_kl_rejects_unsupported_configuration(overrides):
    with pytest.raises(ValueError):
        validate_score_centering_args(centered_local_kl_args(**overrides))


def reference_batch(logits, batch, a):
    loss = logits.new_zeros(())
    offset = 0
    for i, (t, r) in enumerate(zip(batch["total_lengths"], batch["response_lengths"], strict=True)):
        rows = logits.squeeze(0)[offset + t - r - 1 : offset + t - 1]
        term = dense_reference(
            rows,
            batch["rollout_topk_token_ids"][i],
            batch["rollout_topk_log_probs"][i],
            batch["unconcat_tokens"][i][-r:],
            batch["rollout_log_probs"][i],
            batch["advantages"][i],
            ("mis" if a.custom_tis_function_path else "tis") if a.use_tis else "none",
            a.rollout_temperature,
            a.tis_clip_low,
            a.tis_clip,
        )
        mask = batch["loss_masks"][i]
        loss = loss + (term * mask).sum() / mask.sum()
        offset += t
    return loss


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_policy_loss_gradient_matches_dense_reference(mode, dtype, monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    batch = make_batch()
    logits = torch.randn(1, 16, 12, dtype=dtype).requires_grad_()
    a = args(mode=mode)
    reduce = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    loss, metrics = policy_loss_function(a, batch, logits.float(), reduce)
    ref = reference_batch(logits, batch, a)
    # Head-only scalar differs from dense CE by a zero-gradient multiple of sum p log p.
    actual_grad = torch.autograd.grad(loss, logits)[0]
    expected_grad = torch.autograd.grad(ref, logits)[0]
    tol = 0.008 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual_grad, expected_grad, atol=tol, rtol=tol)
    assert set(metrics) >= {"loss", "pg_loss", "sc_correction", "sc_sampler_head_mass"}
    assert actual_grad[0, 5].count_nonzero() == 0  # masked response position


def distributed_worker(rank, world_size, port, layout, mode, disk=False):
    import torch.distributed as dist
    from megatron.core import mpu

    torch.set_num_threads(1)
    group = _cp_dist_helpers.init_worker_process_group(rank, world_size, port)
    is_tp = layout == "tp"
    _cp_dist_helpers.stub_megatron_in_worker(1 if is_tp else world_size, 0 if is_tp else rank)
    # Every rank must create the singleton groups in the same order.
    singles = [dist.new_group([i]) for i in range(world_size)]
    mpu.get_tensor_model_parallel_group = lambda: group if is_tp else singles[rank]
    mpu.get_context_parallel_group = lambda: group
    try:
        batch = make_batch()
        full_logits = torch.randn(16, 12)
        a = args(mode=mode, allgather_cp=layout == "allgather")
        if is_tp:
            local = full_logits[:, rank * 6 : (rank + 1) * 6]
        elif layout == "allgather":
            local = full_logits[rank * 8 : (rank + 1) * 8]
        else:
            row_ids = torch.cat(
                [
                    torch.tensor([i + rank * 2, i + rank * 2 + 1, i + (3 - rank) * 2, i + (3 - rank) * 2 + 1])
                    for i in [0, 8]
                ]
            )
            local = full_logits[row_ids]
        local = local.clone().requires_grad_()
        original = dict(batch)
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            if disk:
                from straw import SharedFilesystemStore
                from straw.tensor import publish_tensors

                with SharedFilesystemStore(directory, "sc", codecs=("tensor.v1",)) as store:
                    for key in ("rollout_topk_token_ids", "rollout_topk_log_probs"):
                        batch[key] = list(
                            publish_tensors(
                                store,
                                {
                                    str(i): value.int() if key.endswith("ids") else value
                                    for i, value in enumerate(batch[key])
                                },
                                submission_id=key,
                            )
                        )
            _check_distributed_batch(
                rank,
                layout,
                is_tp,
                batch,
                original,
                full_logits,
                local,
                a,
                None if is_tp or layout == "allgather" else row_ids,
                disk,
            )
    finally:
        dist.destroy_process_group()


def _check_distributed_batch(rank, layout, is_tp, batch, original, full_logits, local, a, row_ids, disk):
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean, slice_log_prob_with_cp
    from slime.backends.megatron_utils.loss import policy_loss_function

    if not is_tp:
        fields = ["advantages", "rollout_log_probs"]
        if layout != "allgather" and not disk:
            fields += ["rollout_topk_token_ids", "rollout_topk_log_probs"]
        for key in fields:
            batch[key] = [
                slice_log_prob_with_cp(x, t, r)
                for x, t, r in zip(batch[key], batch["total_lengths"], batch["response_lengths"], strict=True)
            ]
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    loss, _ = policy_loss_function(a, batch, local.unsqueeze(0), reducer)
    ref_logits = full_logits.clone().requires_grad_()
    ref = reference_batch(ref_logits.unsqueeze(0), original, a)
    loss.backward()
    ref.backward()
    if is_tp:
        expected = ref_logits.grad[:, rank * 6 : (rank + 1) * 6]
    elif layout == "allgather":
        expected = ref_logits.grad[rank * 8 : (rank + 1) * 8]
    else:
        expected = ref_logits.grad[row_ids]
    torch.testing.assert_close(local.grad, expected, atol=2e-6, rtol=2e-6)
    # Training dumps must restore integer heads without losing CP rows or precision.
    from slime.observability.train_data_utils import restore_context_parallel_fields_to_cpu

    restored = restore_context_parallel_fields_to_cpu(
        {
            key: value
            for key, value in batch.items()
            if key in ("total_lengths", "response_lengths", "rollout_topk_token_ids", "rollout_topk_log_probs")
        },
        lambda *args: pytest.fail("Sampler heads must use their own integer-preserving gather"),
        keep_restored=True,
        allgather_cp=layout == "allgather",
    )
    for key in ("rollout_topk_token_ids", "rollout_topk_log_probs"):
        for actual, reference in zip(restored[key], original[key], strict=True):
            if disk:
                actual = actual.load()
            torch.testing.assert_close(actual, reference.to(actual.dtype))


@pytest.mark.parametrize("layout", ["tp", "zigzag", "allgather"])
@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
def test_distributed_gradients(layout, mode):
    torch.multiprocessing.spawn(distributed_worker, args=(2, _cp_dist_helpers.free_port(), layout, mode), nprocs=2)


def meta(n=1):
    from test_score_centering_binary import binary_meta

    return binary_meta([[3, 1, 4]] * n, [[-0.5, -2.0, -3.0]] * n)


def test_sample_append_resume_tool_tokens_and_serialization():
    a = args()
    s = Sample(tokens=[9])
    s.append_response_tokens(a, tokens=[3], log_probs=[-0.5], meta_info=meta())
    s.append_response_tokens(a, tokens=[8, 9], trainable=False)
    s = Sample.from_dict(s.to_dict())
    s.append_response_tokens(a, tokens=[1], log_probs=[-2.0], meta_info=meta())
    validate_sampler_topk(s, 3)
    assert s.loss_mask == [1, 0, 0, 1]
    assert s.rollout_topk_token_ids[0].tolist() == s.rollout_topk_token_ids[-1].tolist() == [3, 1, 4]
    assert len(s.rollout_topk_log_probs) == s.response_length == 4


def test_missing_topk_fails_before_token_append():
    s = Sample(tokens=[9])
    with pytest.raises(ValueError, match="requires binary"):
        s.append_response_tokens(args(), tokens=[3], log_probs=[-0.5])
    assert s.tokens == [9]
    assert s.response_length == 0


@pytest.mark.parametrize(
    "overrides",
    [
        dict(pg_loss_type="ppo"),
        dict(rollout_top_p=0.0),
        dict(rollout_top_k=8),
        dict(rollout_temperature=0),
        dict(score_centering_top_k=0),
        dict(train_backend="fsdp"),
        dict(custom_generate_function_path="slime.rollout.sglang_streaming_rollout.generate_streaming"),
        dict(use_opd=True),
        dict(loss_type="sft_loss"),
        dict(use_tis=True, tis_clip_low=6),
    ],
)
def test_invalid_configuration(overrides):
    with pytest.raises(ValueError):
        validate_score_centering_args(args(**overrides))


def test_request_and_configuration():
    a = args()
    validate_score_centering_args(a)
    assert score_centering_request(a, {}) == {"return_logprob": True, "top_logprobs_num": 3}
    assert score_centering_request(args(use_score_centering=False), {}) == {}


@pytest.mark.parametrize(
    "params", [{"temperature": 0.6}, {"min_p": 0.1}, {"repetition_penalty": 1.1}, {"regex": "[0-9]+"}]
)
def test_request_rejects_distribution_overrides(params):
    with pytest.raises(ValueError):
        score_centering_request(args(), params)


def test_empty_sample_topk_shape():
    s = Sample(tokens=[0])
    validate_sampler_topk(s, 3)
    assert s.rollout_topk_token_ids.shape == (0, 3)


@pytest.mark.parametrize(
    "ids,logps",
    [
        ([[1, 1, 2]], [[-1.0, -2.0, -3.0]]),
        ([[1, 2, 3]], [[float("nan"), -2.0, -3.0]]),
    ],
)
def test_loaded_sampler_data_is_validated(ids, logps):
    s = Sample(tokens=[0, 1], response_length=1, rollout_topk_token_ids=ids, rollout_topk_log_probs=logps)
    with pytest.raises(ValueError):
        validate_sampler_topk(s, 3)


def test_cli_defaults_and_overrides(monkeypatch):
    import argparse
    from test_megatron_argument_validation import load_slime_arguments_module

    module = load_slime_arguments_module(monkeypatch)
    parser = argparse.ArgumentParser()
    module.get_slime_extra_args_provider()(parser)
    default = parser.parse_args(["--rollout-batch-size", "1"])
    assert default.pg_loss_type is None
    assert default.use_score_centering is False
    assert default.score_centering_top_k == 128
    configured = parser.parse_args(
        [
            "--rollout-batch-size",
            "1",
            "--use-score-centering",
            "--pg-loss-type",
            "reinforce",
            "--score-centering-top-k",
            "32",
            "--use-tis",
            "--custom-tis-function-path",
            "slime.backends.megatron_utils.loss.icepop_function",
            "--tis-clip-low",
            "0.4",
            "--tis-clip",
            "4",
        ]
    )
    validate_score_centering_args(configured)
    assert configured.pg_loss_type == "reinforce"
    assert configured.tis_clip_low == 0.4
    assert configured.tis_clip == 4
    assert configured.score_centering_top_k == 32


@pytest.mark.parametrize("sc", [False, True])
@pytest.mark.parametrize("tis", [False, True])
@pytest.mark.parametrize("pg_loss_type", [None, "reinforce"])
def test_independent_switches_preserve_losses_and_gradients(sc, tis, pg_loss_type, monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils import loss as loss_module
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    a = args(
        pg_loss_type=pg_loss_type,
        use_score_centering=sc,
        use_tis=tis,
        tis_clip_low=0.3,
        tis_clip=1.5,
        opd_full_vocab=False,
        opd_teacher_top_k=0,
        use_opsm=False,
        eps_clip=0.2,
        eps_clip_high=0.2,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False,
    )
    validate_score_centering_args(a)
    batch = make_batch()
    # Deliberately distinguish stored old policy from current policy. SC must
    # use current/sampler weights; the old PPO+TIS path must keep old/sampler.
    batch["log_probs"] = [x + 0.7 for x in batch["rollout_log_probs"]]
    batch["rollout_mask_sums"] = [x.sum() for x in batch["loss_masks"]]
    logits = torch.randn(1, 16, 12).requires_grad_()
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    calls = []
    original_tis = loss_module.vanilla_tis_function

    def tracked_tis(**kwargs):
        calls.append(1)
        return original_tis(**kwargs)

    monkeypatch.setattr(loss_module, "vanilla_tis_function", tracked_tis)
    loss, _ = loss_module.policy_loss_function(a, batch, logits, reducer)
    assert len(calls) == int(tis)
    ref_logits = logits.detach().clone().requires_grad_()
    if sc:
        ref_loss = reference_batch(ref_logits, batch, a)
    else:
        ref_loss = ref_logits.new_zeros(())
        offset = 0
        for i, (t, r) in enumerate(zip(batch["total_lengths"], batch["response_lengths"], strict=True)):
            logp = (ref_logits[0, offset + t - r - 1 : offset + t - 1] / a.rollout_temperature).log_softmax(-1)
            logp = logp.gather(-1, batch["unconcat_tokens"][i][-r:, None]).squeeze(-1)
            ratio = (logp - batch["log_probs"][i]).exp()
            adv, mask = batch["advantages"][i], batch["loss_masks"][i]
            term = (
                -adv * logp
                if pg_loss_type == "reinforce"
                else torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2))
            )
            if tis:
                train_logp = logp.detach() if pg_loss_type == "reinforce" else batch["log_probs"][i]
                term = term * (train_logp - batch["rollout_log_probs"][i]).exp().clamp(0.3, 1.5)
            ref_loss = ref_loss + (term * mask).sum() / mask.sum()
            offset += t
        torch.testing.assert_close(loss, ref_loss, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits)[0], torch.autograd.grad(ref_loss, ref_logits)[0], atol=2e-6, rtol=2e-6
    )


@pytest.mark.parametrize("sc", [False, True])
def test_reinforce_shares_entropy_and_reference_kl(sc, monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    a = args(pg_loss_type="reinforce", use_score_centering=sc, mode="tis")
    batch = make_batch()
    batch["ref_log_probs"] = [x - 0.2 for x in batch["rollout_log_probs"]]
    logits = torch.randn(1, 16, 12).requires_grad_()
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    base, _ = policy_loss_function(a, batch, logits, reducer)
    a.entropy_coef, a.use_kl_loss, a.kl_loss_coef, a.kl_loss_type = 0.13, True, 0.27, "k2"
    actual, metrics = policy_loss_function(a, batch, logits, reducer)
    entropy, kl = logits.new_zeros(()), logits.new_zeros(())
    offset = 0
    for i, (t, r) in enumerate(zip(batch["total_lengths"], batch["response_lengths"], strict=True)):
        logp = (logits[0, offset + t - r - 1 : offset + t - 1] / a.rollout_temperature).log_softmax(-1)
        sampled = logp.gather(-1, batch["unconcat_tokens"][i][-r:, None]).squeeze(-1)
        mask = batch["loss_masks"][i]
        entropy = entropy + (-(logp.exp() * logp).sum(-1) * mask).sum() / mask.sum()
        kl = kl + (0.5 * (sampled - batch["ref_log_probs"][i]).square() * mask).sum() / mask.sum()
        offset += t
    expected = base - a.entropy_coef * entropy + a.kl_loss_coef * kl
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics["entropy_loss"], entropy.detach())
    torch.testing.assert_close(metrics["kl_loss"], kl.detach())
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, "ppo"),
        ({"advantage_estimator": "cispo"}, "cispo"),
        ({"advantage_estimator": "gspo"}, "ppo"),
        ({"pg_loss_type": "reinforce"}, "reinforce"),
        ({"use_score_centering": True}, "reinforce"),
    ],
)
def test_pg_objective_defaults(overrides, expected):
    from slime.utils.ppo_utils import get_pg_loss_type

    a = args(**({"use_score_centering": False} | overrides))
    assert get_pg_loss_type(a) == expected


@pytest.mark.parametrize("estimator", ["gspo", "cispo"])
def test_reinforce_rejects_conflicting_objectives(estimator):
    from slime.utils.ppo_utils import get_pg_loss_type

    with pytest.raises(ValueError, match="cannot combine"):
        get_pg_loss_type(args(use_score_centering=False, pg_loss_type="reinforce", advantage_estimator=estimator))


@pytest.mark.parametrize(
    "path,mode",
    [
        (None, "tis"),
        ("slime.backends.megatron_utils.loss.vanilla_tis_function", "tis"),
        ("slime.backends.megatron_utils.loss.icepop_function", "mis"),
    ],
)
def test_score_centering_uses_shared_is_config(path, mode):
    a = args(use_tis=True, custom_tis_function_path=path, tis_clip_low=0.4, tis_clip=3)
    validate_score_centering_args(a)
    assert get_score_centering_is_config(a) == dict(mode=mode, low=0.4, high=3)
    a.use_tis = False
    assert get_score_centering_is_config(a) == dict(mode="none")


def test_unknown_tis_callback_rejected_only_when_composing():
    a = args(use_tis=True, custom_tis_function_path="my_module.sequence_mask")
    with pytest.raises(ValueError, match="custom loss/mask callbacks"):
        validate_score_centering_args(a)
    a.use_tis = False
    validate_score_centering_args(a)
    a.use_score_centering, a.use_tis = False, True
    validate_score_centering_args(a)


def test_full_argument_validation_accepts_sc_tis_with_rollout_logprobs(monkeypatch):
    from test_megatron_argument_validation import load_slime_arguments_module, make_slime_validate_args

    module = load_slime_arguments_module(monkeypatch)
    a = make_slime_validate_args(
        use_score_centering=True,
        score_centering_top_k=128,
        use_tis=True,
        tis_clip_low=0.0,
        tis_clip=2.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_temperature=1.0,
        use_rollout_logprobs=True,
        loss_type="policy_loss",
        eval_resume_step=None,
    )
    a, _ = module.slime_validate_args(a)
    assert a.use_tis and a.use_score_centering and a.use_rollout_logprobs


@pytest.mark.parametrize("mode", ["tis", "mis"])
def test_shared_weight_rule_preserves_legacy_callbacks(mode):
    from slime.backends.megatron_utils.loss import icepop_function, vanilla_tis_function

    a = args(tis_clip_low=0.5, tis_clip=2.0, use_tis=True)
    ratios = torch.tensor([0.1, 0.5, 1.0, 2.0, 5.0])
    old, sampler = ratios.log() - 3, torch.full_like(ratios, -3)
    actual_ratios = (old - sampler).exp()
    pg = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0], requires_grad=True)
    masks = [torch.ones(5)]
    fn = vanilla_tis_function if mode == "tis" else icepop_function
    loss, returned_masks, metrics = fn(
        a, pg_loss=pg, train_log_probs=[old], rollout_log_probs=[sampler], loss_masks=masks
    )
    expected_weights = (
        actual_ratios.clamp(0.5, 2.0)
        if mode == "tis"
        else torch.where((actual_ratios >= 0.5) & (actual_ratios <= 2.0), actual_ratios, 0)
    )
    torch.testing.assert_close(loss, pg * expected_weights, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(loss.sum(), pg)[0], expected_weights, atol=0, rtol=0)
    torch.testing.assert_close(metrics["tis_clipfrac"], (expected_weights != actual_ratios).float(), atol=0, rtol=0)
    assert returned_masks is masks


@pytest.mark.parametrize("layout", ["tp", "zigzag", "allgather"])
def test_distributed_disk_gradients(layout):
    torch.multiprocessing.spawn(
        distributed_worker, args=(2, _cp_dist_helpers.free_port(), layout, "none", True), nprocs=2
    )


def top_p_batch(top_p=None):
    batch = make_batch()
    batch.pop("rollout_topk_token_ids")
    batch.pop("rollout_topk_log_probs")
    batch.update(rollout_top_p_token_ids=[], rollout_top_p_token_offsets=[], rollout_top_p_log_probs=[])
    for i, r in enumerate(batch["response_lengths"]):
        ids, offsets, logps, sampled = [], [0], [], []
        for row, target in enumerate(batch["unconcat_tokens"][i][-r:]):
            if top_p is None:
                # Ragged sets, including a singleton and a masked environment row.
                support = target[None] if row == 0 else torch.unique(torch.cat((torch.arange(7), target[None])))
                q = torch.randn(len(support)).log_softmax(0)
            else:
                # Known nucleus boundaries: .9 retains one token, .95 retains
                # three, including the token that crosses the threshold.
                probs = torch.tensor([0.91, 0.03, 0.02, 0.01, 0.01, 0.01, 0.002, 0.002, 0.002, 0.001, 0.001, 0.002])
                ordered_ids = (torch.arange(12) + target) % 12
                sorted_probs, order = probs.sort(descending=True)
                keep = sorted_probs.cumsum(0) - sorted_probs <= top_p
                support = ordered_ids[order[keep]]
                q = (sorted_probs[keep] / sorted_probs[keep].sum()).log()
            sampled.append(q[support == target][0])
            if batch["loss_masks"][i][row]:
                ids.extend(support.tolist())
                logps.extend(q.tolist())
            offsets.append(len(ids))
        batch["rollout_top_p_token_ids"].append(torch.tensor(ids, dtype=torch.int32))
        batch["rollout_top_p_token_offsets"].append(torch.tensor(offsets, dtype=torch.int32))
        batch["rollout_top_p_log_probs"].append(torch.tensor(logps))
        batch["rollout_log_probs"][i] = torch.stack(sampled)
    return batch


def top_p_weight(ratio, a):
    if not a.use_tis:
        return torch.ones_like(ratio)
    if a.custom_tis_function_path:
        return torch.where((ratio >= a.tis_clip_low) & (ratio <= a.tis_clip), ratio, 0)
    return ratio.clamp(a.tis_clip_low, a.tis_clip)


def store_top_p_batch(batch, directory):
    from straw import SharedFilesystemStore
    from straw.tensor import publish_tensors

    with SharedFilesystemStore(directory, "top-p", codecs=("tensor.v1",)) as store:
        for key in ("rollout_top_p_token_ids", "rollout_top_p_token_offsets", "rollout_top_p_log_probs"):
            batch[key] = list(
                publish_tensors(store, {str(i): value for i, value in enumerate(batch[key])}, submission_id=key)
            )


def top_p_reference(logits, batch, a, *, centered=True):
    result = logits.sum() * 0
    position = 0
    for i, (total, response) in enumerate(zip(batch["total_lengths"], batch["response_lengths"], strict=True)):
        offsets = batch["rollout_top_p_token_offsets"][i]
        for row in range(response):
            if not batch["loss_masks"][i][row]:
                continue
            start, end = offsets[row : row + 2]
            ids = batch["rollout_top_p_token_ids"][i][start:end].long()
            q = batch["rollout_top_p_log_probs"][i][start:end].exp()
            values = logits[0, position + total - response - 1 + row].float() / a.rollout_temperature
            keep = torch.zeros_like(values, dtype=torch.bool).scatter_(0, ids, True)
            logp = values.masked_fill(~keep, -torch.inf).log_softmax(0)
            coeff = (q * top_p_weight(logp[ids].exp() / q, a)).detach()
            if centered:
                coeff = coeff - top_p_weight(torch.ones_like(q), a) * logp[ids].exp().detach()
            target = batch["unconcat_tokens"][i][-response + row]
            w = top_p_weight((logp[target] - batch["rollout_log_probs"][i][row]).exp(), a).detach()
            loss = -batch["advantages"][i][row] * (w * logp[target] - (coeff * logp[ids]).sum())
            result = result + loss / batch["loss_masks"][i].sum()
        position += total
    return result


def test_request_selects_complete_support():
    top_p = 0.95
    a = args(rollout_top_p=top_p)
    validate_score_centering_args(a)
    params = {"custom_params": {"other": 1}}
    assert score_centering_request(a, params) == {"return_logprob": True}
    assert params["top_p"] == top_p
    assert params["custom_params"] == {"other": 1, "return_top_p_token_ids": True, "return_top_p_log_probs": True}
    with pytest.raises(ValueError, match="configured"):
        score_centering_request(a, {"top_p": 0.8})


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
@pytest.mark.parametrize("delta", [-3.0, 0.0, 0.01])
def test_top_p_matches_existing_centering_without_changing_gradient(mode, delta, monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils.loss import get_score_centering_terms

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    q = torch.tensor([0.94, 0.06], requires_grad=True)
    base = torch.tensor([0.893, 0.057, 0.05]).log()
    logits = base.repeat(1, 2, 1)
    logits[0, 0, 0] += delta
    logits.requires_grad_()
    batch = {
        "total_lengths": [2],
        "response_lengths": [1],
        "unconcat_tokens": [torch.tensor([2, 0])],
        "loss_masks": [torch.ones(1)],
        "rollout_log_probs": [q[:1].log()],
        "rollout_top_p_token_ids": [torch.tensor([0, 1], dtype=torch.int32)],
        "rollout_top_p_token_offsets": [torch.tensor([0, 2], dtype=torch.int32)],
        "rollout_top_p_log_probs": [q.log()],
    }
    a = args(mode=mode, rollout_top_p=0.95, rollout_temperature=1.0)
    terms = get_score_centering_terms(a, batch, logits)
    gradient, q_gradient = torch.autograd.grad(terms["sc_correction"].sum(), (logits, q), allow_unused=True)
    assert q_gradient is None
    assert set(terms) == {"sc_correction", "sc_sampler_head_mass", "sc_train_head_mass"}

    # The unchanged non-top-p helper uses the whole support as its head:
    # this isolates the scalar convention from its usual tail approximation.
    logp = logits[0, 0, :2].log_softmax(0)
    existing, _, _ = score_centering_correction(logp[None], q.log()[None], **get_score_centering_is_config(a))
    torch.testing.assert_close(terms["sc_correction"], existing, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(
        gradient, torch.autograd.grad(existing.sum(), logits, retain_graph=True)[0], rtol=1e-5, atol=1e-7
    )

    # Independently compare with the previous, uncentered top-p objective.
    raw = ((q * top_p_weight(logp.exp() / q, a)).detach() * logp).sum()
    torch.testing.assert_close(gradient, torch.autograd.grad(raw, logits)[0], rtol=1e-5, atol=1e-7)
    assert gradient[0, 0, 2] == 0 and not gradient[0, 1].any()
    if delta == 0:
        assert raw.item() == pytest.approx(-0.2269675, abs=1e-6)
        assert terms["sc_correction"].abs().item() < 1e-7
        assert gradient.abs().max().item() < 1e-7
    elif mode == "none" and delta == 0.01:
        assert 0 < gradient.abs().max().item() < 0.001


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("disk", [False, True])
def test_exact_loss_gradient(mode, dtype, disk, monkeypatch, tmp_path):
    top_p = 0.95
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    batch = top_p_batch(top_p=top_p)
    for offsets, mask in zip(batch["rollout_top_p_token_offsets"], batch["loss_masks"], strict=True):
        assert offsets.diff().tolist() == (3 * mask).tolist()
    original = dict(batch)
    if disk:
        store_top_p_batch(batch, tmp_path)
        from slime.data.tensor import TensorRef

        load = TensorRef.load
        offsets_refs = batch["rollout_top_p_token_offsets"]

        def load_offsets(ref, **kwargs):
            assert ref in offsets_refs, "Loss must slice ids/logprobs instead of loading entire supports"
            return load(ref, **kwargs)

        monkeypatch.setattr(TensorRef, "load", load_offsets)
    a = args(mode=mode, rollout_top_p=top_p)
    logits = torch.randn(1, 16, 12, dtype=dtype).requires_grad_()
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    loss, metrics = policy_loss_function(a, batch, logits.float(), reducer)
    expected = top_p_reference(logits, original, a)
    torch.testing.assert_close(loss, expected, atol=2e-6, rtol=2e-6)
    tol = 0.004 if dtype == torch.bfloat16 else 2e-6
    actual_grad = torch.autograd.grad(loss, logits)[0]
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, logits)[0], atol=tol, rtol=tol)
    old_objective = top_p_reference(logits, original, a, centered=False)
    torch.testing.assert_close(actual_grad, torch.autograd.grad(old_objective, logits)[0], atol=tol, rtol=tol)
    assert metrics["sc_sampler_head_mass"] == pytest.approx(2.0, abs=1e-5)


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_singleton_support_has_zero_correction_and_policy_gradient(mode, dtype, monkeypatch):
    from megatron.core import mpu
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import (
        get_log_probs_and_entropy,
        get_rollout_top_p_logprob_kwargs,
        get_score_centering_terms,
        policy_loss_function,
    )

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0, raising=False)
    batch = top_p_batch()
    for i, response in enumerate(batch["response_lengths"]):
        batch["rollout_top_p_token_ids"][i] = batch["unconcat_tokens"][i][-response:].int()
        batch["rollout_top_p_token_offsets"][i] = torch.arange(response + 1, dtype=torch.int32)
        batch["rollout_top_p_log_probs"][i] = torch.zeros(response)
        batch["rollout_log_probs"][i] = torch.zeros(response)
    a = args(mode=mode, rollout_top_p=0.95)
    # Large differences in the unmasked logits must not affect singleton rows.
    logits = (100 * torch.randn(1, 16, 12, dtype=dtype)).requires_grad_()
    _, sampled = get_log_probs_and_entropy(
        logits.float(),
        args=a,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        **get_rollout_top_p_logprob_kwargs(a, batch),
    )
    for logp in sampled["log_probs"]:
        torch.testing.assert_close(logp, torch.zeros_like(logp), atol=0, rtol=0)
    terms = get_score_centering_terms(a, batch, logits.float())
    torch.testing.assert_close(terms["sc_correction"], torch.zeros(5), atol=0, rtol=0)
    for key in ("sc_sampler_head_mass", "sc_train_head_mass"):
        torch.testing.assert_close(terms[key], torch.ones(5), atol=0, rtol=0)
    correction_grad = torch.autograd.grad(terms["sc_correction"].sum(), logits)[0]
    torch.testing.assert_close(correction_grad, torch.zeros_like(logits), atol=0, rtol=0)
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    loss, _ = policy_loss_function(a, batch, logits.float(), reducer)
    assert loss.item() == 0
    grad = torch.autograd.grad(loss, logits)[0]
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad, torch.zeros_like(logits), atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
def test_exact_correction_cancels_expected_drift(mode):
    a = args(mode=mode)
    logits = torch.tensor([[1.0, -2, 0.3, 0.8]], requires_grad=True)
    ids, offsets = torch.tensor([0, 2, 3]), torch.tensor([0, 3])
    q = torch.tensor([0.1, 0.3, 0.6])
    logp = calculate_ragged_log_probs(logits, ids, offsets, None, 0.8)
    w = top_p_weight(logp.exp() / q, a).detach()
    correction = (q * w * logp).sum()
    expected_loss = (q * (-w * logp + correction)).sum()
    torch.testing.assert_close(
        torch.autograd.grad(expected_loss, logits)[0], torch.zeros_like(logits), atol=2e-7, rtol=0
    )


def top_p_distributed_worker(rank, world_size, port, layout, mode, directory=None):
    import torch.distributed as dist
    from megatron.core import mpu

    torch.set_num_threads(1)
    group = _cp_dist_helpers.init_worker_process_group(rank, world_size, port)
    is_tp = layout == "tp"
    _cp_dist_helpers.stub_megatron_in_worker(1 if is_tp else world_size, 0 if is_tp else rank)
    singles = [dist.new_group([i]) for i in range(world_size)]
    mpu.get_tensor_model_parallel_group = lambda: group if is_tp else singles[rank]
    mpu.get_context_parallel_group = lambda: group
    mpu.get_tensor_model_parallel_rank = lambda: rank if is_tp else 0
    try:
        from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean, slice_log_prob_with_cp
        from slime.backends.megatron_utils.loss import policy_loss_function

        batch = top_p_batch()
        full_logits = torch.randn(16, 12)
        a = args(mode=mode, rollout_top_p=0.95, allgather_cp=layout == "allgather")
        if is_tp:
            local = full_logits[:, rank * 6 : (rank + 1) * 6]
        elif layout == "allgather":
            local = full_logits[rank * 8 : (rank + 1) * 8]
        else:
            row_ids = torch.cat(
                [
                    torch.tensor([i + rank * 2, i + rank * 2 + 1, i + (3 - rank) * 2, i + (3 - rank) * 2 + 1])
                    for i in [0, 8]
                ]
            )
            local = full_logits[row_ids]
        local = local.clone().requires_grad_()
        original = dict(batch)
        if directory is not None:
            from pathlib import Path

            store_top_p_batch(batch, Path(directory) / str(rank))
        if not is_tp:
            for key in ["advantages", "rollout_log_probs"]:
                batch[key] = [
                    slice_log_prob_with_cp(x, t, r)
                    for x, t, r in zip(batch[key], batch["total_lengths"], batch["response_lengths"], strict=True)
                ]
        reducer = get_sum_of_sample_mean(
            batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
        )
        loss, _ = policy_loss_function(a, batch, local.unsqueeze(0), reducer)
        ref_logits = full_logits.clone().requires_grad_()
        expected_loss = top_p_reference(ref_logits.unsqueeze(0), original, a)
        loss.backward()
        expected_loss.backward()
        expected = (
            ref_logits.grad[:, rank * 6 : (rank + 1) * 6]
            if is_tp
            else ref_logits.grad[rank * 8 : (rank + 1) * 8] if layout == "allgather" else ref_logits.grad[row_ids]
        )
        torch.testing.assert_close(local.grad, expected, atol=2e-6, rtol=2e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("layout", ["tp", "zigzag", "allgather"])
@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
@pytest.mark.parametrize("disk", [False, True])
def test_distributed_exact_gradients(layout, mode, disk, tmp_path):
    torch.multiprocessing.spawn(
        top_p_distributed_worker,
        args=(2, _cp_dist_helpers.free_port(), layout, mode, str(tmp_path) if disk else None),
        nprocs=2,
    )


def binary_top_p_meta():
    import pybase64

    def encode(values, dtype):
        return pybase64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode()

    return dict(
        top_p_token_ids=encode([1, 4, 2], "<i4"),
        top_p_token_offsets=encode([0, 2, 3], "<i4"),
        top_p_log_probs=encode(np.log([0.3, 0.7, 1.0]), "<f4"),
        output_token_logprobs=[[float(np.log(0.7)), 4, None], [0.0, 2, None]],
    )


def test_binary_resume_and_masked_environment():
    import json
    from slime.utils.score_centering import decode_score_centering_response, validate_sampler_top_p
    from slime.utils.types import Sample

    a = args(rollout_top_p=0.95)
    sample = Sample(tokens=[8])
    sample.append_response_tokens(a, tokens=[9], trainable=False)
    for _ in range(2):
        meta = decode_score_centering_response(json.dumps({"meta_info": binary_top_p_meta()}), 0)["meta_info"]
        sample.append_response_tokens(a, tokens=[4, 2], log_probs=[float(np.log(0.7)), 0], meta_info=meta)
        sample.append_response_tokens(a, tokens=[9], trainable=False)
        sample = Sample.from_dict(sample.to_dict())
    assert sample.loss_mask == [0, 1, 1, 0, 1, 1, 0]
    assert sample.rollout_top_p_token_offsets.tolist() == [0, 0, 2, 3, 3, 5, 6, 6]
    validate_sampler_top_p(
        sample.rollout_top_p_token_ids,
        sample.rollout_top_p_token_offsets,
        sample.rollout_top_p_log_probs,
        sample.response_length,
        sample.loss_mask,
        sample.tokens[-sample.response_length :],
        sample.rollout_log_probs,
    )
    assert sample.rollout_topk_token_ids is None


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "offsets", "nan", "sampled"])
@pytest.mark.parametrize("disk", [False, True])
def test_invalid_support_rejected(corruption, disk, tmp_path):
    from slime.utils.score_centering import validate_sampler_top_p

    ids, offsets, q = [1, 2], [0, 2], np.log([0.3, 0.7])
    if corruption == "missing":
        q = None
    elif corruption == "duplicate":
        ids = [1, 1]
    elif corruption == "offsets":
        offsets = [0, 1]
    elif corruption == "nan":
        q[0] = np.nan
    if disk:
        from straw import SharedFilesystemStore
        from straw.tensor import publish_tensors

        values = {"ids": torch.tensor(ids), "offsets": torch.tensor(offsets)}
        if q is not None:
            values["logps"] = torch.tensor(q)
        with SharedFilesystemStore(tmp_path, "invalid-top-p", codecs=("tensor.v1",)) as store:
            refs = dict(zip(values, publish_tensors(store, values, submission_id="sample"), strict=True))
        # These deliberately malformed captures have not passed sampler validation.
        from dataclasses import replace

        refs = {key: replace(value, validated=False) for key, value in refs.items()}
        ids, offsets, q = refs["ids"], refs["offsets"], refs.get("logps")
    with pytest.raises(ValueError):
        validate_sampler_top_p(
            ids, offsets, q, 1, tokens=[3] if corruption == "sampled" else [2], sampled_logps=[float(np.log(0.7))]
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.parametrize("mass", [0.6, 0.999898, 1.0001005, 1.5])
def test_sampler_normalization_is_not_rechecked(mass):
    from slime.utils.score_centering import validate_sampler_top_p

    logps = np.log(np.array([mass / 2, mass / 2]))
    validate_sampler_top_p([0, 1], [0, 2], logps, 1)
    sample = Sample(response_length=1, rollout_topk_token_ids=[[0, 1]], rollout_topk_log_probs=[logps])
    validate_sampler_topk(sample, 2)
