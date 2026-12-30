"""--get-mismatch-metrics reports the TIS metrics; only --use-tis lets the built-in TIS functions change the loss."""

from argparse import Namespace

import _cp_dist_helpers  # noqa: F401
import pytest
import torch

from slime.utils.misc import load_function

NUM_GPUS = 0

BUILTINS = [
    "slime.backends.megatron_utils.loss.vanilla_tis_function",
    "slime.backends.megatron_utils.loss.icepop_function",
]


def make_args(**overrides):
    values = dict(
        rollout_data_transport="object-store",
        pg_loss_type=None,
        use_score_centering=False,
        use_tis=False,
        tis_clip_low=0.3,
        tis_clip=1.5,
        custom_tis_function_path=None,
        rollout_temperature=0.8,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        allgather_cp=False,
        log_probs_chunk_size=2,
        entropy_coef=0.0,
        use_kl_loss=False,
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


def make_batch():
    """Two samples whose stored train log-probs differ from the rollout log-probs, so TIS weights are not 1."""
    torch.manual_seed(8)
    total, response = [8, 8], [3, 2]
    tokens = [torch.randint(0, 12, (t,)) for t in total]
    rollout_log_probs = [torch.randn(r).clamp(max=-0.1) for r in response]
    return dict(
        total_lengths=total,
        response_lengths=response,
        unconcat_tokens=tokens,
        loss_masks=[torch.tensor([1, 0, 1]), torch.tensor([1, 1])],
        rollout_mask_sums=[torch.tensor(2), torch.tensor(2)],
        rollout_log_probs=rollout_log_probs,
        log_probs=[x + 0.7 for x in rollout_log_probs],
        advantages=[torch.tensor([1.0, -3.0, -1.0]), torch.tensor([2.0, -0.5])],
    )


@pytest.mark.parametrize("path", BUILTINS)
def test_builtin_tis_function_reweights_the_loss_only_with_use_tis(path):
    tis_func = load_function(path)
    pg_loss = torch.tensor([1.0, 2.0, 3.0])
    kwargs = dict(
        pg_loss=pg_loss,
        train_log_probs=[torch.tensor([0.0, -1.0, -2.0])],
        rollout_log_probs=[torch.tensor([-0.5, -0.5, -0.5])],
        loss_masks=[torch.ones(3)],
    )

    metrics_only, _, metrics = tis_func(args=make_args(use_tis=False), **kwargs)
    weighted, _, weighted_metrics = tis_func(args=make_args(use_tis=True), **kwargs)

    assert torch.equal(metrics_only, pg_loss)
    assert not torch.equal(weighted, pg_loss)
    assert metrics.keys() == weighted_metrics.keys() == {"tis", "tis_clipfrac", "tis_abs"}
    for key in metrics:
        assert torch.equal(metrics[key], weighted_metrics[key])


@pytest.mark.parametrize("path", BUILTINS)
@pytest.mark.parametrize("use_rollout_logprobs", [False, True])
def test_mismatch_metrics_leave_policy_loss_and_gradient_unchanged(path, use_rollout_logprobs, monkeypatch):
    """The training loss with --get-mismatch-metrics (no --use-tis) equals the loss without it.

    use_rollout_logprobs=True is the case where startup forbids --use-tis; TIS weights must not come back here.
    """
    from megatron.core import mpu

    from slime.backends.megatron_utils import loss as loss_module
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    # One rank: no tensor or context parallelism.
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0, raising=False)
    batch = make_batch()
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    logits = torch.randn(1, 16, 12)

    def run(**overrides):
        leaf = logits.clone().requires_grad_()
        a = make_args(use_rollout_logprobs=use_rollout_logprobs, **overrides)
        loss, reported = loss_module.policy_loss_function(a, batch, leaf, reducer)
        return loss, torch.autograd.grad(loss, leaf)[0], reported

    base_loss, base_grad, base_reported = run()
    loss, grad, reported = run(get_mismatch_metrics=True, custom_tis_function_path=path)
    tis_loss, _, _ = run(get_mismatch_metrics=True, custom_tis_function_path=path, use_tis=True)

    torch.testing.assert_close(loss, base_loss, rtol=0, atol=0)
    torch.testing.assert_close(grad, base_grad, rtol=0, atol=0)
    torch.testing.assert_close(reported["pg_loss"], base_reported["pg_loss"], rtol=0, atol=0)
    assert {"tis", "tis_clipfrac", "tis_abs", "ois"} <= reported.keys()
    assert reported["tis_clipfrac"] > 0
    # The same weights do change the loss once --use-tis is on.
    assert not torch.equal(tis_loss, base_loss)


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("split_rollout", [False, True])
def test_opsm_clipfrac_uses_valid_tokens_and_rollout_denominators(monkeypatch, per_token, split_rollout):
    from megatron.core import mpu

    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_context_parallel_group", lambda: None, raising=False)
    batch = make_batch()
    # Uniform logits give log(1/12) < -1 for every token, so both segments pass the KL threshold.
    batch["log_probs"] = [torch.full((r,), -1.0) for r in batch["response_lengths"]]
    batch["advantages"] = [torch.tensor([-1.0, -1.0, -1.0]), torch.tensor([1.0, 1.0])]
    if split_rollout:
        batch["rollout_mask_sums"] = [torch.tensor(4), torch.tensor(4)]
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"], per_token
    )
    args = make_args(use_opsm=True, opsm_delta=0.1, calculate_per_token_loss=per_token)
    logits = torch.zeros(1, 16, 12, requires_grad=True)
    loss, reported = policy_loss_function(args, batch, logits, reducer)
    # Two rejected training tokens, one excluded tool token and two kept training tokens.
    # The outer train step divides by 4 tokens, 1 rollout or 2 rollouts, respectively.
    divisor = 4 if per_token else (1 if split_rollout else 2)
    torch.testing.assert_close(reported["opsm_clipfrac"] / divisor, torch.tensor(0.5))
    grad = torch.autograd.grad(loss, logits)[0]
    assert not grad[:, :8].any()
    assert grad[:, 8:].any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
