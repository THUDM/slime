"""CPU unit test verifying PPO terminal reward assignment under context parallelism.

Under zigzag CP (``cp_size > 1``), rank 0's second chunk can fall entirely inside
sequence padding, leaving the final response token on a non-zero CP rank.
Hardcoding ``if cp_rank == 0: token_level_rewards[-1] += reward`` either raises
``IndexError`` (when rank 0 holds zero response tokens) or injects the terminal
reward onto an early response token instead of the final one.
"""

from __future__ import annotations

import os

import _cp_dist_helpers  # noqa: F401
import pytest
import torch
from _cp_dist_helpers import cp_chunk_response_tensor, free_port, stub_megatron_in_worker


NUM_GPUS = 0

# (total_length, response_length, reward):
# - (20, 10): at cp_size=4, rank 0 has 0 response tokens (previously IndexError).
# - (20, 18): at cp_size=4, rank 0 only owns early tokens [2, 4) while rank 1 owns the final token 19.
# - (4, 3):   at cp_size=2, rank 0's chunk_1 starts at 3 (empty logits_1); rank 1 owns the final token 3.
# - (16, 8):  standard multiple of 2*cp_size where rank 0 owns the final token.
PPO_CP_CASES = [
    (20, 10, 2.5),
    (20, 18, -1.5),
    (4, 3, 3.0),
    (16, 8, 1.25),
]


class _Args:
    advantage_estimator = "ppo"
    normalize_advantages = False
    kl_coef = 0.1
    use_kl_loss = False
    use_rollout_logprobs = False
    use_opd = False
    custom_advantage_function_path = None
    kl_loss_type = "low_var_kl"
    gamma = 0.95
    lambd = 0.9


def _build_full_sequence_inputs():
    total_lengths = [t for t, _, _ in PPO_CP_CASES]
    response_lengths = [r for _, r, _ in PPO_CP_CASES]
    rewards = [rw for _, _, rw in PPO_CP_CASES]
    # Distinct deterministic per-token values/logprobs so any token-position shift is obvious.
    log_probs = [torch.linspace(-1.0, -0.1, r, dtype=torch.float32) for r in response_lengths]
    ref_log_probs = [torch.linspace(-0.5, -0.2, r, dtype=torch.float32) for r in response_lengths]
    values = [torch.linspace(0.1, 0.9, r, dtype=torch.float32) for r in response_lengths]
    loss_masks = [torch.ones(r, dtype=torch.float32) for r in response_lengths]
    return total_lengths, response_lengths, rewards, log_probs, ref_log_probs, values, loss_masks


def _ppo_worker(rank, cp_size, master_port, out_path):
    import torch.distributed as _dist

    stub_megatron_in_worker(cp_size, rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    _dist.init_process_group(backend="gloo", rank=rank, world_size=cp_size)
    try:
        from megatron.core import mpu

        cp_group = _dist.new_group(ranks=list(range(cp_size)))
        mpu.get_context_parallel_group = lambda: cp_group
        mpu.is_pipeline_last_stage = lambda: True

        from slime.backends.megatron_utils.cp_utils import all_gather_with_cp
        from slime.backends.megatron_utils.loss import compute_advantages_and_returns

        total_lengths, response_lengths, rewards, log_probs, ref_log_probs, values, loss_masks = (
            _build_full_sequence_inputs()
        )
        if cp_size > 1:
            local_log_probs = [
                cp_chunk_response_tensor(t, tot, resp)
                for t, tot, resp in zip(log_probs, total_lengths, response_lengths, strict=True)
            ]
            local_ref_log_probs = [
                cp_chunk_response_tensor(t, tot, resp)
                for t, tot, resp in zip(ref_log_probs, total_lengths, response_lengths, strict=True)
            ]
            local_values = [
                cp_chunk_response_tensor(t, tot, resp)
                for t, tot, resp in zip(values, total_lengths, response_lengths, strict=True)
            ]
        else:
            local_log_probs = log_probs
            local_ref_log_probs = ref_log_probs
            local_values = values

        rollout_data = {
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
            "rewards": list(rewards),
            "log_probs": local_log_probs,
            "ref_log_probs": local_ref_log_probs,
            "values": local_values,
            "loss_masks": loss_masks,
        }

        compute_advantages_and_returns(_Args(), rollout_data)

        if cp_size > 1:
            full_advs = [
                all_gather_with_cp(a, tot, resp)
                for a, tot, resp in zip(rollout_data["advantages"], total_lengths, response_lengths, strict=True)
            ]
            full_rets = [
                all_gather_with_cp(r, tot, resp)
                for r, tot, resp in zip(rollout_data["returns"], total_lengths, response_lengths, strict=True)
            ]
        else:
            full_advs = rollout_data["advantages"]
            full_rets = rollout_data["returns"]

        if rank == 0:
            torch.save({"advantages": full_advs, "returns": full_rets}, out_path)
    finally:
        _dist.destroy_process_group()


def _run_ppo_cp(cp_size: int, tmp_path):
    out_path = tmp_path / f"ppo_cp_{cp_size}.pt"
    port = free_port()
    if cp_size == 1:
        _ppo_worker(0, 1, port, out_path)
    else:
        torch.multiprocessing.spawn(
            _ppo_worker,
            args=(cp_size, port, out_path),
            nprocs=cp_size,
            join=True,
        )
    return torch.load(out_path, weights_only=True)


@pytest.mark.unit
@pytest.mark.parametrize("cp_size", [2, 4])
def test_ppo_advantages_and_returns_are_cp_invariant(cp_size: int, tmp_path):
    baseline = _run_ppo_cp(1, tmp_path)
    actual = _run_ppo_cp(cp_size, tmp_path)

    for idx, (tot, resp, _rw) in enumerate(PPO_CP_CASES):
        torch.testing.assert_close(
            actual["returns"][idx],
            baseline["returns"][idx],
            atol=1e-5,
            rtol=1e-5,
            msg=f"PPO returns mismatch for cp_size={cp_size}, total={tot}, response={resp}",
        )
        torch.testing.assert_close(
            actual["advantages"][idx],
            baseline["advantages"][idx],
            atol=1e-5,
            rtol=1e-5,
            msg=f"PPO advantages mismatch for cp_size={cp_size}, total={tot}, response={resp}",
        )
