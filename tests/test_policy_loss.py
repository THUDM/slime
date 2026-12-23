"""CPU tests for PPO policy-loss clipping and its training-path wiring."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from slime.utils.ppo_utils import compute_policy_loss, get_grpo_returns

NUM_GPUS = 0


def test_compute_policy_loss_applies_dual_clip_to_negative_advantages():
    ratios = torch.tensor([2.0, 2.0, 0.5])
    ppo_kl = -ratios.log()
    advantages = torch.tensor([2.0, -2.0, 2.0])

    losses, _ = compute_policy_loss(
        ppo_kl,
        advantages,
        eps_clip=0.2,
        eps_clip_high=0.2,
        eps_clip_c=1.5,
    )

    torch.testing.assert_close(losses, torch.tensor([-2.4, 3.0, -1.0]))


def test_policy_loss_function_forwards_eps_clip_c():
    loss_path = Path(__file__).parents[1] / "slime" / "backends" / "megatron_utils" / "loss.py"
    module = ast.parse(loss_path.read_text())
    policy_loss_function = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "policy_loss_function"
    )
    compute_policy_loss_calls = [
        node
        for node in ast.walk(policy_loss_function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "compute_policy_loss"
    ]

    assert len(compute_policy_loss_calls) == 1
    eps_clip_c_keyword = next(
        (keyword for keyword in compute_policy_loss_calls[0].keywords if keyword.arg == "eps_clip_c"),
        None,
    )
    assert eps_clip_c_keyword is not None
    assert ast.dump(eps_clip_c_keyword.value) == ast.dump(
        ast.Attribute(value=ast.Name(id="args", ctx=ast.Load()), attr="eps_clip_c", ctx=ast.Load())
    )


def _load_megatron_function(filename, name, namespace):
    # Execute the actual training functions without importing the GPU-only Megatron stack.
    path = Path(__file__).parents[1] / "slime" / "backends" / "megatron_utils" / filename
    source = path.read_text()
    function = next(
        node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(
        compile("from __future__ import annotations\n" + ast.get_source_segment(source, function), str(path), "exec"),
        namespace,
    )
    return namespace[name]


@pytest.mark.parametrize("rollout_log_probs", [None, [], [torch.tensor([-0.2, -0.3])]])
def test_actor_recomputes_missing_log_probs_before_advantages(rollout_log_probs):
    compute_advantages = _load_megatron_function(
        "loss.py",
        "compute_advantages_and_returns",
        {
            "torch": torch,
            "mpu": SimpleNamespace(is_pipeline_last_stage=lambda: True),
            "get_grpo_returns": get_grpo_returns,
        },
    )
    args = SimpleNamespace(
        use_rollout_routing_replay=False,
        compute_advantages_and_returns=True,
        loss_type="policy_loss",
        kl_coef=0,
        use_rollout_logprobs=False,
        get_mismatch_metrics=False,
        use_critic=False,
        use_opd=False,
        use_routing_replay=False,
        advantage_estimator="grpo",
        custom_advantage_function_path=None,
        normalize_advantages=False,
    )
    rollout_data = dict(
        num_microbatches=[1],
        global_batch_sizes=[1],
        rewards=[2.0],
        response_lengths=[2],
        total_lengths=[3],
        loss_masks=[torch.tensor([1, 1])],
    )
    if rollout_log_probs is not None:
        rollout_data["rollout_log_probs"] = rollout_log_probs

    computed = []

    def compute_log_prob(*args, **kwargs):
        computed.append(True)
        return {"log_probs": [torch.tensor([-0.2, -0.3])]}

    class AdvantagesComputed(Exception):
        pass

    def compute_advantages_and_stop(args, data):
        compute_advantages(args, data)
        raise AdvantagesComputed  # No need to execute the optimizer in a CPU wiring test.

    train_actor = _load_megatron_function(
        "actor.py",
        "train_actor",
        {
            "get_data_iterator": lambda data: None,
            "timer": lambda name: nullcontext(),
            "inverse_timer": lambda name: nullcontext(),
            "compute_advantages_and_returns": compute_advantages_and_stop,
        },
    )
    actor = SimpleNamespace(
        args=args,
        weights_backuper=SimpleNamespace(backup_tags=[]),
        compute_log_prob=compute_log_prob,
        _switch_model=lambda tag: None,
        _active_model_tag="actor",
    )
    with pytest.raises(AdvantagesComputed):
        train_actor(actor, 0, rollout_data)
    assert len(computed) == (0 if rollout_log_probs else 1)
    torch.testing.assert_close(rollout_data["kl"][0], torch.zeros(2))
    torch.testing.assert_close(rollout_data["advantages"][0], torch.full((2,), 2.0))


def test_advantage_computation_reports_missing_response_shape():
    compute_advantages = _load_megatron_function(
        "loss.py", "compute_advantages_and_returns", {"mpu": SimpleNamespace(is_pipeline_last_stage=lambda: True)}
    )
    with pytest.raises(ValueError, match="requires log_probs, rollout_log_probs, or values"):
        compute_advantages(SimpleNamespace(kl_coef=0, use_rollout_logprobs=True), {})


def test_custom_advantage_computation_can_handle_empty_shape_list():
    def custom_advantages(args, data):
        data["advantages"] = data["returns"] = []

    compute_advantages = _load_megatron_function(
        "loss.py",
        "compute_advantages_and_returns",
        {
            "mpu": SimpleNamespace(is_pipeline_last_stage=lambda: True),
            "load_function": lambda path: custom_advantages,
        },
    )
    data = {"values": []}
    args = SimpleNamespace(
        kl_coef=0,
        use_rollout_logprobs=False,
        custom_advantage_function_path="custom_advantages",
        use_opd=False,
        normalize_advantages=False,
    )
    compute_advantages(args, data)
    assert data["kl"] == data["advantages"] == data["returns"] == []


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("scalar_metrics", [False, True])
def test_training_loss_keeps_metric_values_normalization_and_gradients(per_token, dtype, scalar_metrics):
    # Exercise the actual wrapper without importing the optional Megatron stack.
    path = Path(__file__).parents[1] / "slime" / "backends" / "megatron_utils" / "loss.py"
    source = path.read_text()
    function = next(
        node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "loss_function"
    )
    logits = torch.tensor([1.5, 2.0], dtype=dtype, requires_grad=True)
    metrics = {"loss": logits.square().mean(), "one_element": logits[:1]}
    if scalar_metrics:
        metrics.update(count=3, fraction=0.25)
    args = SimpleNamespace(
        loss_type="policy_loss",
        calculate_per_token_loss=per_token,
        recompute_loss_function=False,
        allgather_cp=False,
    )
    batch = {
        "loss_masks": [torch.tensor([0.0, 1.0, 1.0])],
        "total_lengths": [5],
        "response_lengths": [3],
        "rollout_mask_sums": [2],
    }
    namespace = {
        "torch": torch,
        "mpu": SimpleNamespace(get_data_parallel_world_size=lambda **_: 2, get_context_parallel_world_size=lambda: 2),
        "get_sum_of_sample_mean": lambda *args: None,
        "policy_loss_function": lambda *args: (logits.square().mean(), metrics),
    }
    exec(
        compile("from __future__ import annotations\n" + ast.get_source_segment(source, function), str(path), "exec"),
        namespace,
    )
    loss, normalizer, report = namespace["loss_function"](args, batch, 4, 128, logits)
    # The former construction defines the supported scalar shapes and dtypes.
    expected = torch.tensor(
        [torch.tensor(2.0) if per_token else 0]
        + [value.detach() if isinstance(value, torch.Tensor) else value for value in metrics.values()]
    )
    torch.testing.assert_close(report["values"], expected)
    assert report["keys"] == list(metrics)
    assert not report["values"].requires_grad
    assert report["values"].grad_fn is None
    torch.testing.assert_close(normalizer, torch.tensor(2.0) if per_token else torch.tensor(1))
    loss.backward()
    scale = 2 if per_token else 4 / 128 * 2
    torch.testing.assert_close(logits.grad, logits.detach() * scale)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
