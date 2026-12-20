import sys
import types
from argparse import Namespace

import pytest
import torch

from slime.utils.ppo_utils import compute_approx_kl

NUM_GPUS = 0


def test_ppo_estimator_does_not_corrupt_logged_kl(monkeypatch):
    previous_loss = sys.modules.pop("slime.backends.megatron_utils.loss", None)
    previous_cp_utils = sys.modules.pop("slime.backends.megatron_utils.cp_utils", None)

    mpu_stub = types.SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda: True,
    )
    megatron_mod = types.ModuleType("megatron")
    core_mod = types.ModuleType("megatron.core")
    core_mod.mpu = mpu_stub
    monkeypatch.setitem(sys.modules, "megatron", megatron_mod)
    monkeypatch.setitem(sys.modules, "megatron.core", core_mod)

    try:
        from slime.backends.megatron_utils.loss import compute_advantages_and_returns

        log_probs = [torch.tensor([0.5, 0.7, 0.9])]
        ref_log_probs = [torch.tensor([0.4, 0.5, 0.6])]
        expected_kl = compute_approx_kl(log_probs[0], ref_log_probs[0], kl_loss_type="k1")
        rollout_data = {
            "log_probs": log_probs,
            "ref_log_probs": ref_log_probs,
            "rewards": [1.0],
            "values": [torch.zeros(3)],
            "response_lengths": [3],
            "total_lengths": [5],
            "loss_masks": [torch.ones(3)],
        }
        args = Namespace(
            advantage_estimator="ppo",
            kl_coef=0.05,
            kl_loss_type="k1",
            use_rollout_logprobs=False,
            custom_advantage_function_path=None,
            normalize_advantages=False,
            use_opd=False,
            gamma=1.0,
            lambd=1.0,
        )
        compute_advantages_and_returns(args, rollout_data)
        torch.testing.assert_close(rollout_data["kl"][0], expected_kl)
    finally:
        if previous_loss is None:
            sys.modules.pop("slime.backends.megatron_utils.loss", None)
        else:
            sys.modules["slime.backends.megatron_utils.loss"] = previous_loss
        if previous_cp_utils is None:
            sys.modules.pop("slime.backends.megatron_utils.cp_utils", None)
        else:
            sys.modules["slime.backends.megatron_utils.cp_utils"] = previous_cp_utils


def _check_ppo_rewards(rank, port, response_length):
    from _cp_dist_helpers import cp_chunk_response_tensor, init_worker_process_group, stub_megatron_in_worker

    stub_megatron_in_worker(2, rank)
    group = init_worker_process_group(rank, 2, port)
    try:
        from megatron.core import mpu

        from slime.backends.megatron_utils.loss import compute_advantages_and_returns

        mpu.is_pipeline_last_stage = lambda: True
        mpu.get_context_parallel_group = lambda: group
        args = Namespace(
            advantage_estimator="ppo",
            kl_coef=0.0,
            use_rollout_logprobs=False,
            custom_advantage_function_path=None,
            normalize_advantages=False,
            use_opd=False,
            gamma=0.5,
            lambd=1.0,
        )
        # For 9 tokens the last prediction (row 7) belongs to rank 1.
        # An aligned sample in the same batch still ends on rank 0.
        lengths = [(9, response_length), (12, 6)]
        rewards = [2.0, -1.0]
        data = {
            "values": [cp_chunk_response_tensor(torch.zeros(r), t, r) for t, r in lengths],
            "rewards": rewards,
            "response_lengths": [r for _, r in lengths],
            "total_lengths": [t for t, _ in lengths],
        }
        compute_advantages_and_returns(args, data)
        for i, (total, response) in enumerate(lengths):
            # Zero values and KL leave only the discounted terminal reward.
            expected = rewards[i] * args.gamma ** torch.arange(response - 1, -1, -1)
            local = cp_chunk_response_tensor(expected, total, response)
            torch.testing.assert_close(data["advantages"][i], local)
            torch.testing.assert_close(data["returns"][i], local)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("response_length", [7, 1])
def test_ppo_terminal_reward_follows_last_prediction(response_length):
    from _cp_dist_helpers import free_port

    torch.multiprocessing.spawn(_check_ppo_rewards, args=(free_port(), response_length), nprocs=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
