"""CPU checks for TRIAGE, from segment math through Megatron loss scaling."""

import argparse
import math
import sys
from types import ModuleType
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn
import torch.multiprocessing as mp
from _cp_dist_helpers import free_port, init_worker_process_group, stub_megatron_in_worker
from megatron.core import mpu
from test_megatron_argument_validation import load_slime_arguments_module, make_slime_validate_args
from test_mismatch_metrics_loss import make_args

from slime.backends.megatron_utils import loss
from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean, slice_log_prob_with_cp, slice_with_cp
from slime.utils.triage import (
    TriageConfig,
    compute_triage_gate_weights,
    compute_triage_repair_penalty,
    compute_triage_step_metadata,
    count_triage_segments,
    validate_triage_args,
)

NUM_GPUS = 0

DEFAULTS = dict(
    gate_segment_size=64,
    gate_mean_gap_threshold=-0.15,
    gate_mean_gap_weight=0.3,
    gate_severe_gap_threshold=-0.45,
    gate_severe_weight=0.1,
    gate_tail_gap_threshold=-1.5,
    gate_tail_count=2,
    repair_segment_size=128,
    repair_gap_threshold=-0.03,
    repair_huber_beta=0.022360679775,
    repair_coef=0.015,
)


def test_config_round_trip():
    assert TriageConfig().to_dict() == DEFAULTS
    assert TriageConfig.from_args(argparse.Namespace()) == TriageConfig()
    changed = TriageConfig(repair_coef=0, gate_segment_size=1)
    assert TriageConfig.from_dict(changed.to_dict()) == changed
    with pytest.raises(ValueError, match="unknown_option"):
        TriageConfig.from_dict({"unknown_option": 1})
    validate_triage_args(argparse.Namespace(triage_gate_segment_size=0))


@pytest.mark.parametrize("name", ["gate_segment_size", "repair_segment_size", "gate_tail_count"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 2.5])
def test_positive_int_fields(name, value):
    with pytest.raises(ValueError, match=name):
        TriageConfig(**{name: value})
    with pytest.raises(ValueError, match="segment_size"):
        count_triage_segments([], value)


@pytest.mark.parametrize("name", [k for k, v in DEFAULTS.items() if isinstance(v, float)])
@pytest.mark.parametrize("value", [True, False, math.nan, math.inf, -math.inf])
def test_finite_fields(name, value):
    with pytest.raises(ValueError, match=name):
        TriageConfig(**{name: value})
    with pytest.raises(ValueError, match=name):
        validate_triage_args(argparse.Namespace(use_triage=True, **{f"triage_{name}": value}))


@pytest.mark.parametrize(
    "options",
    [
        dict(gate_mean_gap_threshold=0.01),
        dict(gate_severe_gap_threshold=-0.14),
        dict(gate_severe_gap_threshold=0.1),
        dict(gate_tail_gap_threshold=0.01),
        dict(gate_mean_gap_weight=1.01),
        dict(gate_mean_gap_weight=0),
        dict(gate_severe_weight=1e-9),
        dict(gate_severe_weight=0.31),
        dict(repair_gap_threshold=0.01),
        dict(repair_huber_beta=0),
        dict(repair_huber_beta=-1),
        dict(repair_coef=-0.01),
    ],
)
def test_invalid_ranges(options):
    with pytest.raises(ValueError):
        TriageConfig(**options)


@pytest.fixture
def ray_stub(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", ModuleType("ray"))


@pytest.fixture
def parse(monkeypatch, ray_stub):
    module = load_slime_arguments_module(monkeypatch)
    parser = module.get_slime_extra_args_provider()(argparse.ArgumentParser())

    def validate(*flags):
        args = parser.parse_args(["--rollout-batch-size", "1", "--num-rollout", "1", *flags])
        # Fill in arguments supplied by the Megatron parser in a training run.
        return module.slime_validate_args(make_slime_validate_args(**vars(args)))[0]

    return validate


def test_cli_help(monkeypatch):
    module = load_slime_arguments_module(monkeypatch)
    parser = module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    actions = {a.dest: a for a in parser._actions if a.dest.startswith("triage_")}
    assert actions.keys() == {f"triage_{name}" for name in DEFAULTS}
    assert all(a.help and a.help != argparse.SUPPRESS for a in actions.values())
    assert "Gate only" in " ".join(parser.format_help().split())


def test_cli_defaults_and_overrides(parse):
    args = parse()
    assert not args.use_triage
    assert {k: getattr(args, f"triage_{k}") for k in DEFAULTS} == DEFAULTS
    values = dict(zip(DEFAULTS, [4, -0.2, 1.0, -0.2, 1e-8, 0.0, 3, 5, 0.0, 0.3, 0.0], strict=True))
    flags = [f"--triage-{k.replace('_', '-')}={v}" for k, v in values.items()]
    args = parse("--use-triage", *flags)
    assert args.use_triage and TriageConfig.from_args(args).to_dict() == values


@pytest.mark.parametrize(
    "flags,match",
    [
        (["--use-score-centering"], "score-centering"),
        (["--pg-loss-type", "reinforce"], "pg-loss-type"),
        (["--advantage-estimator", "cispo"], "pg-loss-type"),
        (["--loss-type", "sft_loss"], "loss-type"),
        (["--triage-repair-coef", "-1"], "repair_coef"),
    ],
)
def test_cli_rejects_incompatible_options(parse, flags, match):
    with pytest.raises(ValueError, match=match):
        parse("--use-triage", *flags)


@pytest.mark.parametrize("estimator", ["ppo", "grpo", "gspo", "reinforce_plus_plus"])
@pytest.mark.parametrize("flag", ["--use-tis", "--use-rollout-logprobs"])
def test_cli_supported_modes(parse, estimator, flag):
    args = parse("--use-triage", "--advantage-estimator", estimator, "--normalize-advantages", flag)
    assert args.use_triage and getattr(args, flag[2:].replace("-", "_"))


def test_cli_mismatch_metrics_and_tis_exclusion(parse):
    path = "slime.backends.megatron_utils.loss.vanilla_tis_function"
    assert parse("--use-triage", "--get-mismatch-metrics", "--custom-tis-function-path", path).get_mismatch_metrics
    with pytest.raises(AssertionError, match="use_rollout_logprobs"):
        parse("--use-triage", "--use-rollout-logprobs", "--use-tis")


@pytest.mark.parametrize(
    "gaps,weight",
    [
        ([-0.3, 0], 1.0),  # At the threshold.
        ([-0.6, 0.1], 0.3),
        ([-0.9, 0], 0.3),
        ([-1.2, 0.1], 0.1),
        ([-1.5, 1.5], 1.0),
        ([-1.6, 1.6], 0.55),
        ([-1.6, 1.0], 0.3),  # Mean wins.
        ([-1.6, -1.6, 2.5], 0.1),  # Tail wins.
        ([-2, -2, -2, 6], 0.1),
    ],
)
def test_gate_closed_form(gaps, weight):
    delta = torch.tensor([gaps] * 3, dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([[-1.0], [0.0], [1.0]], requires_grad=True).expand_as(delta)
    weights, gated = compute_triage_gate_weights(delta, adv, torch.ones_like(delta), TriageConfig())
    raw = torch.ones_like(delta)
    raw[0, :-1] = weight
    torch.testing.assert_close(weights, raw / raw.mean(1, keepdim=True), atol=1e-14, rtol=1e-14)
    assert torch.equal(gated, raw < 1)
    torch.testing.assert_close(weights.sum(1), torch.full_like(weights[:, 0], len(gaps)))
    assert not weights.requires_grad and not gated.requires_grad
    (grad,) = torch.autograd.grad((weights * delta).sum(), delta)
    assert torch.equal(grad, weights)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_tail_saturation_and_single_token(dtype):
    config = TriageConfig(gate_severe_weight=1e-8, gate_tail_count=1)
    delta = torch.tensor([[-2.0]], dtype=dtype)
    w, gated = compute_triage_gate_weights(delta, delta, -delta, config)
    penalty = compute_triage_repair_penalty(delta, -delta, -delta, config)
    assert w.dtype == penalty.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert gated.item() and w.item() == 1.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_repair_closed_form(dtype):
    config = TriageConfig(repair_segment_size=3)
    # A violation, a non-violation, a negative sum, a zero sum and an exact boundary.
    delta = torch.tensor([[-0.2, 4, -0.4, 0, 0, 0, -1, -1, -1, -1, -1, -1, -0.03]], dtype=dtype, requires_grad=True)
    adv = torch.tensor([[2, -10, -1, 1, 1, 1, 1, -1, -1, 1, -1, 0, 1]], dtype=dtype, requires_grad=True)
    mask = torch.ones_like(delta)
    mask[0, 1] = 0
    penalty = compute_triage_repair_penalty(delta, adv, mask, config)
    beta, v = config.repair_huber_beta, 0.27
    root = math.sqrt(1 + (v / beta) ** 2)
    assert penalty.item() == pytest.approx(beta**2 * (root - 1), rel=1e-6 if dtype == torch.float32 else 1e-14)
    grad, adv_grad = torch.autograd.grad(penalty, (delta, adv), allow_unused=True)
    assert adv_grad is None
    expected = torch.zeros_like(delta)
    expected[0, [0, 2]] = -v / root / 2
    torch.testing.assert_close(grad, expected, atol=0, rtol=1e-6 if dtype == torch.float32 else 1e-14)


@pytest.mark.parametrize("packed", [False, True])
def test_uniform_gate_preserves_long_response_mass(packed):
    gap = -torch.ones(1, 32768)
    values = list(gap) if packed else gap
    mask = list(-gap) if packed else -gap
    weights, gated = compute_triage_gate_weights(values, values, mask, TriageConfig())
    assert gated[0].all()
    torch.testing.assert_close(weights[0], torch.ones_like(gap[0]), rtol=2e-6, atol=0)


def test_repair_quadratic_and_linear_limits():
    config = TriageConfig(repair_gap_threshold=0)
    beta = config.repair_huber_beta
    for v, expected in [(beta * 1e-4, 0.5e-8 * beta**2), (beta * 1e5, beta**2 * 1e5)]:
        delta = torch.full((1, 4), -v, dtype=torch.float64, requires_grad=True)
        penalty = compute_triage_repair_penalty(delta, -delta, torch.ones_like(delta), config)
        assert penalty.item() == pytest.approx(expected, rel=2e-5, abs=0)
        (grad,) = torch.autograd.grad(penalty, delta)
        assert (grad.abs() < beta / 4).all()


@pytest.mark.parametrize("length,count", [(1, 1), (4, 1), (5, 2)])
def test_segment_boundaries(length, count):
    assert count_triage_segments(torch.ones(1, length), 4).item() == count


def test_segment_origin_and_internal_holes():
    # Segments [1, 4), [4, 7), [7, 10). The middle one is empty.
    mask = torch.tensor([[0, 1, 0, 1, 0, 0, 0, 1, 0, 1]])
    gap = torch.tensor([[0, -0.5, 0, -0.1, 0, 0, 0, -1, 0, 0]])
    adv = torch.tensor([[0, -3, 0, 1, 0, 0, 0, 3, 0, -1]])
    assert count_triage_segments(mask, 3) == 2
    w, gated = compute_triage_gate_weights(gap, adv, mask, TriageConfig(gate_segment_size=3))
    assert gated.nonzero().tolist() == [[0, 1], [0, 3]]
    torch.testing.assert_close(w[mask.bool()], torch.tensor([0.3, 0.3, 1, 1]) / 0.65)
    assert (w[~mask.bool()] == 1).all()


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_packed_and_padded_parity_with_nonfinite_padding(invalid):
    config = TriageConfig(gate_segment_size=2, repair_segment_size=3)
    lengths = [7, 0, 4, 2, 1]
    mask = torch.tensor([[0, 1, 0, 1, 1, 1, 0], [0] * 7, [1, 1, 0, 1, 0, 0, 0], [0] * 7, [1, 0, 0, 0, 0, 0, 0]])
    gap = torch.linspace(-1, -0.1, mask.numel(), dtype=torch.float64).view_as(mask)
    adv = torch.ones_like(gap)
    adv[0, :3] = -1
    adv[2] = -1

    def pack(x):
        return [row[:n] for row, n in zip(x, lengths, strict=True)]

    def evaluate(x, a, m):
        w, gated = compute_triage_gate_weights(x, a, m, config)
        penalty = compute_triage_repair_penalty(x, a, m, config)
        (grad,) = torch.autograd.grad(penalty, leaf)
        assert penalty > 0 and torch.isfinite(grad).all() and (grad[mask == 0] == 0).all()
        return w, gated, penalty, grad

    leaf = gap.requires_grad_()
    w, gated, penalty, grad = evaluate(leaf, adv, mask)
    assert gated.any() and (w[mask == 0] == 1).all() and not gated[mask == 0].any()
    torch.testing.assert_close((w * mask).sum(1), mask.sum(1).double())
    leaf = gap.detach().masked_fill(mask == 0, invalid).requires_grad_()
    adv = adv.masked_fill(mask == 0, invalid)
    torch.testing.assert_close(evaluate(leaf, adv, mask), (w, gated, penalty, grad), rtol=0, atol=0)
    actual = evaluate(pack(leaf), pack(adv), pack(mask))
    torch.testing.assert_close(actual, (pack(w), pack(gated), penalty, grad), rtol=0, atol=0)
    for size in [2, 3]:
        assert count_triage_segments(pack(mask), size) == count_triage_segments(mask, size)


@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 5), (2, 4)])
@pytest.mark.parametrize("packed", [False, True])
def test_empty_or_inactive(shape, packed):
    x = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
    values = list(x.unbind()) if packed else x
    count = count_triage_segments(values, 2)
    assert count.dtype == torch.int64 and count.shape == () and count == 0
    weights, gated = compute_triage_gate_weights(values, values, values, TriageConfig())
    assert len(weights) == len(gated) == len(values)
    assert all((w == 1).all() and not g.any() for w, g in zip(weights, gated, strict=True))
    penalty = compute_triage_repair_penalty(values, values, values, TriageConfig())
    assert penalty.shape == () and penalty == 0
    if not packed or values:
        assert penalty.dtype == torch.float64
        (grad,) = torch.autograd.grad(penalty, x)
        assert torch.equal(grad, torch.zeros_like(x))


def test_empty_repair_keeps_zero_gradients_connected():
    inputs = [torch.empty(2, 0, requires_grad=True) for _ in range(3)]
    penalty = compute_triage_repair_penalty(*inputs, TriageConfig())
    for grad in torch.autograd.grad(penalty, inputs):
        assert grad.shape == (2, 0)


@pytest.mark.parametrize("fn", [compute_triage_gate_weights, compute_triage_repair_penalty])
def test_invalid_inputs(fn):
    x = torch.zeros(1, 2)
    for bad in [x.flatten(), x.T, list(x), x[:, :1]]:
        with pytest.raises(ValueError):
            fn(x, bad, x, TriageConfig())
    for bad in [[], [x], [x[0][:1]], [x[0], x[0]]]:
        with pytest.raises(ValueError):
            fn(list(x), list(x), bad, TriageConfig())


def test_step_counts_and_gate_only_fast_path(monkeypatch):
    masks = [torch.tensor([1, 0, 1]), torch.zeros(3)]
    kwargs = dict(calculate_per_token_loss=True, step_global_batch_size=2)
    assert compute_triage_step_metadata(masks, TriageConfig(repair_segment_size=2), **kwargs) == {
        "triage_num_repair_segments": 2,
        "triage_step_loss_denom": 3.0,
    }
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **kw: pytest.fail("unexpected collective"))
    monkeypatch.setattr("slime.utils.triage.count_triage_segments", lambda *a: pytest.fail("unexpected count"))
    assert compute_triage_step_metadata(masks, TriageConfig(repair_coef=0), dp_size=2, **kwargs) == {}
    assert compute_triage_step_metadata([], TriageConfig(repair_coef=0), dp_size=2, **kwargs) == {}


@pytest.mark.parametrize("per_token", [True, False])
def test_empty_step_metadata(per_token):
    metadata = compute_triage_step_metadata(
        [], TriageConfig(), calculate_per_token_loss=per_token, step_global_batch_size=3
    )
    assert metadata == {"triage_num_repair_segments": 0, "triage_step_loss_denom": 0.0 if per_token else 3.0}


@pytest.mark.parametrize(
    "masks,local",
    [
        ([], [0, 0]),
        ([torch.ones(3), torch.zeros(1)], [1, 4]),
        ([torch.tensor([1.0, 2**-25]), torch.empty(0), torch.tensor([0.5, 0.75])], [2, 3.25 + 2**-25]),
    ],
)
def test_step_uses_one_dp_collective(monkeypatch, masks, local):
    group = object()
    calls = []

    def reduce_counts(counts, **kwargs):
        assert counts.device == torch.device("cpu") and counts.dtype == torch.float64
        calls.append((counts.tolist(), kwargs))
        counts.add_(torch.tensor([4, 11]))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", reduce_counts)
    metadata = compute_triage_step_metadata(
        masks,
        TriageConfig(),
        calculate_per_token_loss=True,
        step_global_batch_size=4,
        dp_group=group,
        dp_size=2,
        device=torch.device("cpu"),
    )
    assert calls == [(local, {"op": dist.ReduceOp.SUM, "group": group})]
    assert metadata == {"triage_num_repair_segments": local[0] + 4, "triage_step_loss_denom": local[1] + 11}


@pytest.mark.parametrize("missing", [None, [-1.0], [-1.0] * 3])
def test_batch_builder_checks_every_sample(ray_stub, missing):
    from slime.data.batch_builder import BatchBuilder
    from slime.utils.types import Sample

    args = make_args(
        use_triage=True,
        reward_key=None,
        rewards_normalization=False,
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
    )
    builder = BatchBuilder(args)
    samples = [
        Sample(index=i, tokens=[0, 1, 2], response_length=2, reward=1, rollout_log_probs=[-1.0, -2.0])
        for i in range(2)
    ]
    assert builder.convert(samples)["rollout_log_probs"] == [[-1.0, -2.0]] * 2
    samples[1].rollout_log_probs = missing
    with pytest.raises(ValueError, match="TRIAGE requires rollout_log_probs for every response token"):
        builder.convert(samples)
    args.use_triage = False
    assert builder.convert(samples)["rollout_log_probs"] == [[-1.0, -2.0], missing]
    samples[0].rollout_log_probs = None
    assert "rollout_log_probs" not in builder.convert(samples)


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda **kw: 1, raising=False)


def _args(**kwargs):
    return make_args(
        use_triage=True,
        triage_gate_segment_size=4,
        triage_repair_segment_size=4,
        rollout_temperature=1.0,
        recompute_loss_function=False,
        log_probs_chunk_size=0,
        **kwargs,
    )


def _batch():
    # Four prompts, each followed by eight tokens. The last segment spans both CP ranks.
    logits = torch.randn(4, 12, 5, generator=torch.Generator().manual_seed(91)) * 0.2
    current = logits[:, 3:11].log_softmax(-1)[:, :, 0]
    gaps = torch.tensor(
        [
            [-0.2, -0.2, -0.35, 0.05, -0.2, -0.1, -0.3, -0.2],
            [-0.4] * 8,
            [-0.4] * 4 + [-0.9, 0.1, -0.9, -0.9],
            [-0.2] * 8,
        ]
    )
    masks = torch.tensor([[1] * 8, [1, 1, 0, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 1, 1], [0] * 8])
    advantages = torch.tensor([[-1.0] * 4 + [1.0] * 4, [2.0] * 8, [0.5] * 4 + [-1.0] * 4, [1.0] * 8])
    return logits.requires_grad_(), dict(
        total_lengths=[12] * 4,
        response_lengths=[8] * 4,
        unconcat_tokens=[torch.zeros(12, dtype=torch.long)] * 4,
        loss_masks=list(masks),
        rollout_mask_sums=list(masks.sum(1)),
        advantages=list(advantages),
        log_probs=list(current + 0.04),
        rollout_log_probs=list(current - gaps),
    )


def _select(batch, indices):
    return {key: [values[i] for i in indices] for key, values in batch.items()}


def _policy(args, batch, logits):
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        batch.get("rollout_mask_sums"),
        args.calculate_per_token_loss,
    )
    value, report = loss.policy_loss_function(args, batch, logits.reshape(1, -1, 5), reducer)
    return value, torch.autograd.grad(value, logits)[0], report


def test_disabled_is_bitwise_identical(single_rank, monkeypatch):
    logits, batch = _batch()
    args = _args(use_tis=True)
    del args.use_triage
    monkeypatch.setattr(loss, "_triage_terms", lambda *a: pytest.fail("unexpected TRIAGE work"))
    baseline = _policy(args, batch, logits)
    args.use_triage = False
    actual = _policy(args, batch, logits)
    assert not any(key.startswith("triage_") for key in actual[2])
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


@pytest.mark.parametrize("bypass", [False, True])
def test_missing_rollout_log_probs(single_rank, bypass):
    logits, batch = _batch()
    del batch["rollout_log_probs"]
    with pytest.raises(ValueError, match="TRIAGE requires rollout_log_probs in batch"):
        _policy(_args(use_rollout_logprobs=bypass), batch, logits)


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("mode", ["ppo", "tis", "rollout", "metrics", "gspo"])
@pytest.mark.parametrize("coef", [0.0, 0.015])
def test_policy_matches_manual_gate_tis_and_repair(single_rank, monkeypatch, per_token, mode, coef):
    args = _args(
        calculate_per_token_loss=per_token,
        use_tis=mode == "tis",
        get_mismatch_metrics=mode == "metrics",
        use_rollout_logprobs=mode == "rollout",
        advantage_estimator="gspo" if mode == "gspo" else "grpo",
        triage_repair_coef=coef,
    )
    logits, batch = _batch()
    batch = _select(batch, [0, 1])
    logits = logits[:2]
    lp = logits[:, 3:11].log_softmax(-1)[:, :, 0]
    rollout = torch.stack(batch["rollout_log_probs"])
    old = torch.stack(batch["log_probs"])
    ratio = (lp - (rollout if args.use_rollout_logprobs else old)).exp()
    mask = torch.stack(batch["loss_masks"])
    if mode == "gspo":
        ratio = (((lp - old) * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)).exp()
    adv = torch.stack(batch["advantages"])
    pg = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2))
    raw = torch.ones_like(lp)
    raw[0, :3] = 0.3
    weights = raw / raw.mean(1, keepdim=True)
    pg = pg * weights

    if args.use_tis or args.get_mismatch_metrics:
        # Inspect the input to TIS to distinguish the order of two multiplications.
        vanilla = loss.vanilla_tis_function

        def inspect(**kwargs):
            torch.testing.assert_close(kwargs["pg_loss"], pg.flatten())
            return vanilla(**kwargs)

        monkeypatch.setattr(loss, "vanilla_tis_function", inspect)
    if coef == 0:
        monkeypatch.setattr(loss, "compute_triage_repair_penalty", lambda *a: pytest.fail("unexpected Repair"))
    actual, grad, reported = _policy(args, batch, logits)
    if args.use_tis:
        pg = pg * (old - rollout).exp().clamp(args.tis_clip_low, args.tis_clip)
    pg_sum = (pg * mask).sum(1)
    expected_pg = pg_sum.sum() if per_token else (pg_sum / mask.sum(1)).sum()
    # Two positive segments of three valid segments. The second sample has a masked hole.
    gaps = lp - rollout
    means = torch.stack([gaps[0, 4:].mean(), gaps[1, [0, 1, 3]].mean()])
    beta = 0.022360679775
    penalty = (beta * torch.hypot(means + 0.03, means.new_tensor(beta)) - beta**2).sum()
    denom = 11 if per_token else 2
    repair = coef * denom / 3 * penalty
    expected = expected_pg + repair
    (expected_grad,) = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(grad, expected_grad, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(reported["pg_loss"], expected_pg)
    assert reported["triage_repair_loss"].item() == pytest.approx(repair.item(), rel=1e-6)
    assert reported["triage_gated_token_frac"].item() == (3 if per_token else 3 / 8)
    assert reported["triage_gate_weight_mean"].item() == pytest.approx(denom)
    assert all(not x.requires_grad for x in reported.values())


def test_rejection_does_not_change_gate_metrics_or_repair(single_rank, monkeypatch):
    logits, batch = _batch()
    args = _args(use_tis=True)
    _, _, reference = _policy(args, batch, logits)

    def reject(**kwargs):
        return kwargs["pg_loss"], [torch.zeros_like(m) for m in kwargs["loss_masks"]], {}

    monkeypatch.setattr(loss, "vanilla_tis_function", reject)
    value, grad, report = _policy(args, batch, logits)
    assert value == reference["triage_repair_loss"] > 0
    assert grad.abs().sum() > 0
    for key in reference:
        if key.startswith("triage_"):
            assert report[key] == reference[key]


@pytest.mark.parametrize("denom", [11, 11.0, torch.tensor(11)])
def test_whole_step_denominator_fallbacks(single_rank, denom):
    logits, batch = _batch()
    batch = _select(batch, [0, 1])
    logits = logits[:2]
    args = _args()
    del batch["rollout_mask_sums"]
    _, _, separate = _policy(args, batch, logits)
    batch["rollout_mask_sums"] = [denom] * 2
    _, _, shared = _policy(args, batch, logits)
    assert shared["triage_repair_loss"] * 2 == separate["triage_repair_loss"]
    batch["loss_masks"] = [torch.zeros(8)] * 2
    value, grad, report = _policy(args, batch, logits)
    assert value == report["triage_repair_loss"] == 0
    assert not grad.any()


@pytest.mark.parametrize("per_token,expected_denom", [(False, 2), (True, 3)])
def test_repair_fallback_with_empty_response(single_rank, per_token, expected_denom):
    masks = [torch.empty(0), torch.ones(2)]
    batch = {"loss_masks": masks, "rollout_mask_sums": [0, 0]}
    delta = [torch.empty(0), torch.full((2,), -0.5)]
    config = TriageConfig()
    penalty = compute_triage_repair_penalty(delta, masks, masks, config)
    actual = loss._triage_repair_loss(_args(calculate_per_token_loss=per_token), batch, config, delta, masks)
    assert actual == expected_denom * config.repair_coef * penalty > 0


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("coef", [0.0, 0.015])
def test_recompute_loss_parity(single_rank, per_token, coef):
    args = _args(calculate_per_token_loss=per_token, triage_repair_coef=coef, use_tis=True)
    logits, batch = _batch()
    batch.update(
        compute_triage_step_metadata(
            batch["loss_masks"],
            TriageConfig.from_args(args),
            calculate_per_token_loss=per_token,
            step_global_batch_size=4,
        )
    )

    def run(recompute):
        args.recompute_loss_function = recompute
        leaf = logits.detach().clone().requires_grad_()
        value, normalizer, report = loss.loss_function(args, batch, 1, 4, leaf.reshape(1, -1, 5))
        (grad,) = torch.autograd.grad(value, leaf)
        assert "triage_repair_loss" in report["keys"] and grad.abs().sum() > 0
        return report["keys"], (value, normalizer, grad, report["values"])

    keys, baseline = run(False)
    recomputed_keys, actual = run(True)
    assert recomputed_keys == keys
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


def test_train_step_peeks_at_current_vpp_schedule(monkeypatch):
    packed = ModuleType("megatron.core.packed_seq_params")
    packed.PackedSeqParams = object
    monkeypatch.setitem(sys.modules, packed.__name__, packed)
    from slime.backends.megatron_utils.data import get_data_iterator

    monkeypatch.setattr(mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: 2, raising=False)
    _, data = _batch()
    data["micro_batch_indices"] = [[1], [0], [2, 3], [3]]
    iterators = get_data_iterator(data)
    assert len(iterators) == 2
    assert all(it.micro_batch_indices is data["micro_batch_indices"] for it in iterators)
    assert all(it.rollout_data["loss_masks"] is data["loss_masks"] for it in iterators)

    config = TriageConfig(repair_segment_size=4)
    for start, count, expected in [(0, 2, 3), (2, 1, 2), (3, 1, 0)]:
        masks = iterators[0].peek("loss_masks", count)
        metadata = compute_triage_step_metadata(
            masks, config, calculate_per_token_loss=False, step_global_batch_size=len(masks)
        )
        assert metadata["triage_num_repair_segments"] == expected
        assert [it.offset for it in iterators] == [start, start]
        for it in iterators:
            consumed = [mask for _ in range(count) for mask in it.get_next(["loss_masks"])["loss_masks"]]
            assert len(consumed) == len(masks)
            assert all(actual is peeked for actual, peeked in zip(consumed, masks, strict=True))
            assert it.offset == start + count


def _step(per_token, schedule, *, dp_group=None, dp_size=1, world=None):
    # Logging backends are optional in the CPU test environment.
    with patch.dict(sys.modules, {"slime.observability.logging_utils": ModuleType("logging_utils")}):
        from slime.observability.train_metric_utils import reduce_train_step_metrics

    args = _args(calculate_per_token_loss=per_token, use_tis=True, triage_repair_coef=0.5)
    logits, data = _batch()
    cp_size = mpu.get_context_parallel_world_size()
    metadata = compute_triage_step_metadata(
        [data["loss_masks"][i] for mb in schedule for i in mb],
        TriageConfig.from_args(args),
        calculate_per_token_loss=per_token,
        step_global_batch_size=4,
        dp_group=dp_group,
        dp_size=dp_size,
    )
    assert metadata == {"triage_num_repair_segments": 5, "triage_step_loss_denom": 19.0 if per_token else 4.0}
    reports = []
    tokens = torch.zeros((), dtype=torch.int64)
    for indices in schedule:
        batch = _select(data, indices)
        batch.update(metadata)
        for key in ("advantages", "log_probs", "rollout_log_probs"):
            batch[key] = [slice_log_prob_with_cp(x, 12, 8) for x in batch[key]]
        local_logits = torch.cat([slice_with_cp(logits[i], 0) for i in indices]).unsqueeze(0)
        scaled, normalizer, report = loss.loss_function(args, batch, len(schedule), 4, local_logits)
        reports.append(report)
        if per_token:
            tokens += normalizer
        else:
            scaled = scaled / normalizer / len(schedule)
        scaled.backward()

    # Simulate Megatron's gradient sync. Per-token mode sums and divides by the
    # CP-replicated token count. Per-rollout mode averages over the DDP group.
    grad = logits.grad
    dist.all_reduce(grad, group=world)
    if per_token:
        dist.all_reduce(tokens, group=world)
        grad /= tokens
    else:
        grad /= dp_size * cp_size
    metrics = reduce_train_step_metrics(
        reports,
        calculate_per_token_loss=per_token,
        step_global_batch_size=4,
        cp_size=cp_size,
        dp_with_cp_group=world,
    )
    assert grad.abs().sum() > 0 and metrics["triage_repair_loss"] > 0
    assert 0 < metrics["triage_gated_token_frac"] < 1
    assert metrics["triage_gate_weight_mean"] == pytest.approx(18 / 19 if per_token else 3 / 4)
    return grad, {k: v for k, v in metrics.items() if k.startswith("triage_")}


@pytest.mark.parametrize("per_token", [False, True])
def test_microbatch_invariance(single_rank, monkeypatch, per_token):
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    whole = _step(per_token, [[0, 1, 2, 3]])
    split = _step(per_token, [[0], [1, 2, 3]])
    torch.testing.assert_close(whole, split, rtol=1e-6, atol=1e-9)


def _distributed_worker(rank, port):
    world = init_worker_process_group(rank, 4, port)
    try:
        # Three empty ranks still participate in the same double-precision reduction.
        metadata = compute_triage_step_metadata(
            [torch.tensor([0.75, 0.5])] if rank == 0 else [],
            TriageConfig(),
            calculate_per_token_loss=True,
            step_global_batch_size=1,
            dp_group=world,
            dp_size=world.size(),
            device=torch.device("cpu"),
        )
        assert metadata == {"triage_num_repair_segments": 1, "triage_step_loss_denom": 1.25}

        # Reuse four workers. Each topology partitions them into independent replicas
        # of the same full step, with a singleton TP group for the vocabulary loss.
        single = [dist.new_group([i]) for i in range(4)][rank]
        pair = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])][rank // 2]
        column = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])][rank % 2]
        mpu.get_tensor_model_parallel_group = lambda: single
        for per_token in (False, True):
            for group, dp, cp in [
                (single, single, single),
                (pair, pair, single),
                (pair, single, pair),
                (world, column, pair),
            ]:
                stub_megatron_in_worker(cp.size(), cp.rank())
                mpu.get_context_parallel_group = lambda cp=cp: cp
                mpu.get_data_parallel_world_size = lambda with_context_parallel, group=group, dp=dp: (
                    group.size() if with_context_parallel else dp.size()
                )
                indices = list(range(dp.rank(), 4, dp.size()))
                actual = _step(per_token, [indices[::2], indices[1::2]], dp_group=dp, dp_size=dp.size(), world=group)
                if group.size() == 1:
                    reference = actual
                else:
                    torch.testing.assert_close(actual, reference, rtol=2e-6, atol=1e-8)
    finally:
        dist.destroy_process_group()


def test_distributed_gradients_and_metrics():
    mp.spawn(_distributed_worker, args=(free_port(),), nprocs=4, join=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
