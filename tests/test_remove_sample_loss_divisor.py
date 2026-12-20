"""CPU tests for the per-rollout-mean loss divisor with removed samples.

``BatchBuilder`` zeroes the loss mask of every sample with ``remove_sample=True``.
Such a rollout adds nothing to the numerator of the per-rollout-mean loss, so it
must not count in the divisor either. The LR scheduler keeps the full rollout
count, because it tracks samples seen rather than the loss.
"""

import ast
import math
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from slime.utils.dp_schedule import count_loss_rollouts_per_step

NUM_GPUS = 0
ROOT = Path(__file__).parents[1]
LOSS_PATH = ROOT / "slime" / "backends" / "megatron_utils" / "loss.py"
CP_UTILS_PATH = ROOT / "slime" / "backends" / "megatron_utils" / "cp_utils.py"
MODEL_PATH = ROOT / "slime" / "backends" / "megatron_utils" / "model.py"


def _function_node(path, name):
    source = path.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return source, node


def _exec_function(path, name, namespace):
    # Run the real function body without importing the optional Megatron stack.
    source, node = _function_node(path, name)
    code = "from __future__ import annotations\n" + ast.get_source_segment(source, node)
    exec(compile(code, str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.unit
def test_count_loss_rollouts_one_sample_per_rollout():
    # Rollouts 2 and 3 were removed: their loss masks are all zero.
    assert count_loss_rollouts_per_step([0, 1, 2, 3], [2, 3, 0, 0], global_batch_size=4) == [2]
    assert count_loss_rollouts_per_step([0, 1, 2, 3], [2, 3, 2, 3], global_batch_size=4) == [4]


@pytest.mark.unit
def test_count_loss_rollouts_multi_sample_rollouts_and_steps():
    # ``rollout_mask_sums`` is the per-rollout total broadcast to each sample.
    # Rollout 0 keeps loss tokens, rollout 1 is fully removed (step 0);
    # rollout 2 keeps loss tokens, rollout 3 is removed (step 1);
    # rollout 4 does not fill a step and is trimmed, as in build_dp_schedule.
    rollout_indices = [0, 0, 1, 1, 2, 3, 4]
    rollout_mask_sums = [5, 5, 0, 0, 3, 0, 7]
    assert count_loss_rollouts_per_step(rollout_indices, rollout_mask_sums, global_batch_size=2) == [1, 1]


@pytest.mark.unit
def test_count_loss_rollouts_all_removed():
    assert count_loss_rollouts_per_step([0, 1], [0, 0], global_batch_size=2) == [0]


def _per_rollout_mean_step_loss(loss_masks, *, global_batch_size):
    """One training step of the real ``loss_function`` with CP=1, DP=1, one micro-batch."""
    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        get_data_parallel_world_size=lambda **_: 1,
    )
    get_sum_of_sample_mean = _exec_function(CP_UTILS_PATH, "get_sum_of_sample_mean", {"torch": torch, "mpu": mpu})
    response_lengths = [len(mask) for mask in loss_masks]
    rollout_mask_sums = [mask.sum() for mask in loss_masks]  # one sample per rollout
    divisor = count_loss_rollouts_per_step(
        list(range(len(loss_masks))), [int(s) for s in rollout_mask_sums], global_batch_size=global_batch_size
    )[0]

    def policy_loss_function(args, batch, logits, sum_of_sample_mean):
        # Every loss token has the value 1.0, so each kept rollout contributes 1.0.
        return sum_of_sample_mean(logits), {"loss": sum_of_sample_mean(logits).detach()}

    loss_function = _exec_function(
        LOSS_PATH,
        "loss_function",
        {
            "torch": torch,
            "mpu": mpu,
            "get_sum_of_sample_mean": get_sum_of_sample_mean,
            "policy_loss_function": policy_loss_function,
        },
    )
    args = SimpleNamespace(
        loss_type="policy_loss", calculate_per_token_loss=False, recompute_loss_function=False, allgather_cp=False
    )
    batch = {
        "loss_masks": loss_masks,
        "total_lengths": [n + 1 for n in response_lengths],
        "response_lengths": response_lengths,
        "rollout_mask_sums": rollout_mask_sums,
    }
    logits = torch.ones(sum(response_lengths), requires_grad=True)
    loss, _, _ = loss_function(args, batch, 1, max(divisor, 1), logits)
    return loss


@pytest.mark.unit
def test_removed_samples_do_not_shrink_per_rollout_mean_loss():
    kept = [torch.ones(2), torch.ones(3)]
    removed = [torch.zeros(2), torch.zeros(3)]  # remove_sample=True

    # The three cases from the bug report: all three steps hold the same two
    # kept rollouts, so they must give the same loss.
    assert _per_rollout_mean_step_loss(kept + kept, global_batch_size=4).item() == pytest.approx(1.0)
    assert _per_rollout_mean_step_loss(kept + removed, global_batch_size=4).item() == pytest.approx(1.0)
    assert _per_rollout_mean_step_loss(kept, global_batch_size=2).item() == pytest.approx(1.0)


@pytest.mark.unit
def test_step_with_every_rollout_removed_gives_zero_loss():
    removed = [torch.zeros(2), torch.zeros(3)]
    loss = _per_rollout_mean_step_loss(removed, global_batch_size=2)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("step_loss_batch_size", "expected_loss_divisor"),
    [
        (2, 2),
        (0, 1),
        (None, 4),
    ],
)
def test_train_one_step_uses_loss_divisor_for_loss_and_full_count_for_scheduler(
    step_loss_batch_size, expected_loss_divisor
):
    recorded = {}
    args = SimpleNamespace(
        custom_megatron_before_train_step_hook_path=None,
        check_for_nan_in_loss_and_grad=True,
        ci_test=False,
        enable_mtp_training=False,
        seq_length=16,
        micro_batch_size=1,
        decoder_seq_length=None,
        calculate_per_token_loss=False,
        save_debug_train_data=None,
        data_pad_size_multiplier=1,
        allgather_cp=False,
    )

    def fake_loss_function(loss_args, batch, num_microbatches, divisor, logits):
        recorded["loss_divisor"] = divisor
        return torch.tensor(0.0), torch.tensor(1), {"keys": ["loss"], "values": torch.tensor([0.0, 1.0])}

    def fake_forward_backward(*, forward_step_func, data_iterator, model, **kwargs):
        output_tensor, loss_closure = forward_step_func(data_iterator, model[0])
        _, _, report = loss_closure(output_tensor)
        return [report]

    def fake_reduce_metrics(losses_reduced, *, step_global_batch_size, **kwargs):
        recorded["metric_divisor"] = step_global_batch_size
        return {"loss": 1.0}

    model_chunk = SimpleNamespace(zero_grad_buffer=lambda: None)
    model = [lambda **kwargs: torch.ones(2)]
    model[0].zero_grad_buffer = model_chunk.zero_grad_buffer

    train_one_step = _exec_function(
        MODEL_PATH,
        "train_one_step",
        {
            "os": os,
            "math": math,
            "partial": partial,
            "torch": torch,
            "get_args": lambda: args,
            "get_batch": lambda *a, **kw: {
                "tokens": torch.zeros(1, 2, dtype=torch.long),
                "packed_seq_params": None,
                "full_loss_masks": None,
                "multimodal_train_inputs": None,
            },
            "_with_rollout_top_p_token_keys": lambda _args, keys: keys,
            "loss_function": fake_loss_function,
            "get_forward_backward_func": lambda: fake_forward_backward,
            "_wrap_forward_step_with_microbatch_pbar": lambda forward, _pbar: forward,
            "mpu": SimpleNamespace(
                is_pipeline_last_stage=lambda **kwargs: True,
                get_context_parallel_world_size=lambda: 1,
                get_data_parallel_group=lambda **kwargs: None,
            ),
            "train_metric_utils": SimpleNamespace(reduce_train_step_metrics=fake_reduce_metrics),
        },
    )

    optimizer = SimpleNamespace(zero_grad=lambda: None, step=lambda: (True, 1.0, 0))
    scheduler = SimpleNamespace(step=lambda *, increment: recorded.__setitem__("scheduler_increment", increment))

    train_one_step(
        args,
        0,
        0,
        None,
        model,
        optimizer,
        scheduler,
        1,
        4,
        step_loss_batch_size=step_loss_batch_size,
    )

    assert recorded["loss_divisor"] == expected_loss_divisor
    assert recorded["metric_divisor"] == expected_loss_divisor
    assert recorded["scheduler_increment"] == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
