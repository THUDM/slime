"""CUDA parity test for fused PPO log-probability and entropy calculation."""

from __future__ import annotations

import os
import socket

import pytest
import torch

from slime.utils.ppo_utils import calculate_log_probs_and_entropy

NUM_GPUS = 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("response_length", [0, 1])
def test_cp_empty_response_backward_with_large_logits(monkeypatch, response_length):
    from argparse import Namespace

    mpu = pytest.importorskip("megatron.core").mpu
    from slime.backends.megatron_utils.loss import get_responses

    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 1)
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 20 * 2**30:
        pytest.skip("Large-index backward needs 20 GiB of free GPU memory")
    # Cross the 32-bit indexing boundary. Rank 1 owns no response rows even
    # when the other CP rank has one response token.
    logits = torch.empty(1, 32768, 65537, device="cuda", requires_grad=True)
    rows, tokens = next(
        get_responses(
            logits,
            args=Namespace(rollout_temperature=1.0, allgather_cp=False),
            unconcat_tokens=[torch.zeros(65536, device="cuda", dtype=torch.long)],
            total_lengths=[65536],
            response_lengths=[response_length],
        )
    )
    assert rows.shape == (0, 65537) and tokens.numel() == 0
    rows.sum().backward()
    torch.cuda.synchronize()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("cp_rank,response_length", [(0, 4096), (1, 4096), (0, 6144), (1, 6144)])
def test_cp_response_backward_avoids_duplicate_full_logit_gradients(monkeypatch, cp_rank, response_length):
    from argparse import Namespace

    mpu = pytest.importorskip("megatron.core").mpu
    from slime.backends.megatron_utils.loss import get_responses

    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: cp_rank)
    torch.cuda.empty_cache()
    logits = torch.ones(1, 4096, 8192, device="cuda", requires_grad=True)
    tokens = torch.zeros(8192, device="cuda", dtype=torch.long)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    rows, _ = next(
        get_responses(
            logits,
            args=Namespace(rollout_temperature=1.0, allgather_cp=False),
            unconcat_tokens=[tokens],
            total_lengths=[8192],
            response_lengths=[response_length],
        )
    )
    rows.sum().backward()
    torch.cuda.synchronize()
    # At most one gathered response and one dense input gradient, plus small
    # index tensors. Separate CP slices require multiple dense gradients.
    assert torch.cuda.max_memory_allocated() - baseline < 2.1 * logits.numel() * logits.element_size()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_chunked_backward_avoids_retained_softmax_and_gradient_join_peak():
    from slime.utils.ppo_utils import _calculate_log_probs_and_entropy_chunk

    def measure(legacy):
        torch.cuda.empty_cache()
        logits = torch.randn(2048, 8192, device="cuda", requires_grad=True)
        tokens = torch.arange(2048, device="cuda")
        mask = torch.ones_like(logits, dtype=torch.bool)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        if legacy:
            chunks = [
                _calculate_log_probs_and_entropy_chunk(
                    rows,
                    ids,
                    None,
                    with_entropy=True,
                    with_entropy_grad=False,
                    log_prob_keep_mask=keep,
                )[0]
                for rows, ids, keep in zip(logits.split(128), tokens.split(128), mask.split(128), strict=True)
            ]
            values = torch.cat(chunks)
        else:
            values, _ = calculate_log_probs_and_entropy(
                logits,
                tokens,
                None,
                with_entropy=True,
                with_entropy_grad=False,
                chunk_size=128,
                log_prob_keep_mask=mask,
            )
        values.sum().backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - baseline

    legacy_peak = measure(True)
    recompute_peak = measure(False)
    # This workload must save at least half of one full FP32 vocabulary tensor.
    assert legacy_peak - recompute_peak > 2048 * 8192 * 4 // 2


# Megatron's JIT fused CE can differ from the same Python-level expression by
# one fp32 ulp in the unmasked path.
FORWARD_ATOL = 1e-7
FORWARD_RTOL = 0.0
# Entropy values are O(1) in this parity fixture; allow a small difference from
# the memory-saving CUDA reduction without relaxing log-prob parity.
ENTROPY_FORWARD_ATOL = 1e-4
BACKWARD_ATOL = 1e-8
BACKWARD_RTOL = 0.0
# Entropy backward uses a separate memory-saving CUDA reduction.
ENTROPY_BACKWARD_ATOL = 1e-6

PARITY_SCENARIOS = [
    (-1, False, False, False),
    (-1, False, True, False),
    (-1, False, True, True),
    (-1, True, False, False),
    (-1, True, True, False),
    (-1, True, True, True),
    (2, False, False, False),
    (2, False, True, False),
    (2, False, True, True),
    (2, True, False, False),
    (2, True, True, False),
    (2, True, True, True),
]


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _full_logits() -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0, 0.5, -1.0],
            [4.0, 1.0, 0.5, 2.0, 3.0, 0.0],
            [-1.0, 3.0, 2.0, 0.0, 1.0, 5.0],
            [0.2, -0.4, 1.7, -2.0, 3.3, 0.0],
        ],
        dtype=torch.float32,
    )


def _keep_mask() -> torch.Tensor:
    return torch.tensor(
        [
            [False, True, False, True, False, False],  # target 5 is absent.
            [False, True, False, False, True, False],  # target 0 is absent.
            [True, False, True, False, False, True],  # target 3 is absent.
            [False, True, False, True, False, False],  # target 2 is absent.
        ],
        dtype=torch.bool,
    )


def _weighted_loss(
    log_probs: torch.Tensor,
    entropy: torch.Tensor | None,
    *,
    logprob_weights: torch.Tensor,
    entropy_weights: torch.Tensor | None,
) -> torch.Tensor:
    loss = (log_probs.squeeze(-1) * logprob_weights).sum()
    if entropy is not None and entropy_weights is not None:
        loss = loss + (entropy * entropy_weights).sum()
    return loss


def _legacy_compute_log_probs(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    process_group,
    keep_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    from megatron.core.fusions.fused_cross_entropy import fused_vocab_parallel_cross_entropy

    if keep_mask is not None:
        keep_mask = keep_mask.clone()
        vocab_local = keep_mask.size(-1)
        vocab_start = process_group.rank() * vocab_local
        local_tokens = tokens - vocab_start
        on_shard = (local_tokens >= 0) & (local_tokens < vocab_local)
        rows = torch.nonzero(on_shard, as_tuple=False).squeeze(-1)
        if rows.numel() > 0:
            keep_mask[rows, local_tokens[rows]] = True
        logits = logits.masked_fill(~keep_mask, float("-inf"))

    return -fused_vocab_parallel_cross_entropy(logits.unsqueeze(1), tokens.unsqueeze(1), process_group)


class _LegacyVocabParallelEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits: torch.Tensor, process_group) -> torch.Tensor:
        logits_max = vocab_parallel_logits.max(dim=-1, keepdim=True).values
        torch.distributed.all_reduce(logits_max, op=torch.distributed.ReduceOp.MAX, group=process_group)
        normalized_vocab_parallel_logits = vocab_parallel_logits - logits_max
        normalized_exp_logits = normalized_vocab_parallel_logits.exp_()
        normalized_sum_exp_logits = normalized_exp_logits.sum(dim=-1, keepdim=True)
        torch.distributed.all_reduce(normalized_sum_exp_logits, group=process_group)
        softmax_logits = normalized_exp_logits.div_(normalized_sum_exp_logits)
        sum_softmax_times_logits = (softmax_logits * vocab_parallel_logits).sum(dim=-1, keepdim=True)
        torch.distributed.all_reduce(sum_softmax_times_logits, group=process_group)
        entropy = logits_max + normalized_sum_exp_logits.log() - sum_softmax_times_logits
        ctx.save_for_backward(vocab_parallel_logits, softmax_logits, sum_softmax_times_logits)
        return entropy.squeeze(dim=-1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        vocab_parallel_logits, softmax_logits, sum_softmax_times_logits = ctx.saved_tensors
        grad_input = softmax_logits * (sum_softmax_times_logits - vocab_parallel_logits)
        grad_input = grad_input * grad_output.unsqueeze(dim=-1)
        return grad_input, None


def _legacy_compute_entropy_from_logits(logits: torch.Tensor, process_group) -> torch.Tensor:
    return _LegacyVocabParallelEntropy.apply(logits, process_group)


def _assert_logprob_backward_close(actual_grad: torch.Tensor, legacy_grad: torch.Tensor) -> None:
    # Megatron's fused vocab-parallel CE backward quantizes the log-prob
    # gradient to bfloat16 on CUDA. The new implementation keeps fp32 grads, so
    # compare this branch at the legacy kernel's effective precision.
    if actual_grad.is_cuda:
        actual_grad = actual_grad.to(torch.bfloat16)
        legacy_grad = legacy_grad.to(torch.bfloat16)
    torch.testing.assert_close(actual_grad, legacy_grad, rtol=BACKWARD_RTOL, atol=BACKWARD_ATOL)


def _assert_legacy_parity(
    *,
    process_group,
    device: torch.device,
    logits: torch.Tensor,
    tokens: torch.Tensor,
    keep_mask: torch.Tensor | None,
    chunk_size: int,
    with_entropy: bool,
    entropy_has_grad: bool,
) -> None:
    log_probs, entropy = calculate_log_probs_and_entropy(
        logits,
        tokens,
        tp_group=process_group,
        with_entropy=with_entropy,
        chunk_size=chunk_size,
        log_prob_keep_mask=keep_mask,
        with_entropy_grad=entropy_has_grad,
    )

    legacy_logits = logits.detach().clone().requires_grad_()
    legacy_log_probs = _legacy_compute_log_probs(legacy_logits.clone(), tokens, process_group, keep_mask=keep_mask)

    torch.testing.assert_close(log_probs, legacy_log_probs, rtol=FORWARD_RTOL, atol=FORWARD_ATOL)
    if with_entropy:
        legacy_entropy = _legacy_compute_entropy_from_logits(legacy_logits.clone(), process_group)
        torch.testing.assert_close(entropy, legacy_entropy, rtol=FORWARD_RTOL, atol=ENTROPY_FORWARD_ATOL)
        assert entropy.requires_grad == entropy_has_grad
    else:
        legacy_entropy = None
        assert entropy is None

    logprob_weights = torch.tensor([0.25, -0.5, 1.5, -0.75], dtype=torch.float32, device=device)
    logprob_logits = logits.detach().clone().requires_grad_()
    logprob_values, _ = calculate_log_probs_and_entropy(
        logprob_logits,
        tokens,
        tp_group=process_group,
        with_entropy=with_entropy,
        chunk_size=chunk_size,
        log_prob_keep_mask=keep_mask,
        with_entropy_grad=entropy_has_grad,
    )
    legacy_logprob_logits = logits.detach().clone().requires_grad_()
    legacy_logprob_values = _legacy_compute_log_probs(
        legacy_logprob_logits.clone(), tokens, process_group, keep_mask=keep_mask
    )
    _weighted_loss(
        logprob_values,
        None,
        logprob_weights=logprob_weights,
        entropy_weights=None,
    ).backward()
    _weighted_loss(
        legacy_logprob_values,
        None,
        logprob_weights=logprob_weights,
        entropy_weights=None,
    ).backward()
    _assert_logprob_backward_close(logprob_logits.grad, legacy_logprob_logits.grad)

    if with_entropy and entropy_has_grad:
        entropy_weights = torch.tensor([0.55, -0.2, 1.8, 0.4], dtype=torch.float32, device=device)
        entropy_logits = logits.detach().clone().requires_grad_()
        _, entropy_values = calculate_log_probs_and_entropy(
            entropy_logits,
            tokens,
            tp_group=process_group,
            with_entropy=True,
            chunk_size=chunk_size,
            log_prob_keep_mask=keep_mask,
            with_entropy_grad=True,
        )
        legacy_entropy_logits = logits.detach().clone().requires_grad_()
        legacy_entropy_values = _legacy_compute_entropy_from_logits(legacy_entropy_logits.clone(), process_group)
        (entropy_values * entropy_weights).sum().backward()
        (legacy_entropy_values * entropy_weights).sum().backward()
        torch.testing.assert_close(
            entropy_logits.grad,
            legacy_entropy_logits.grad,
            rtol=BACKWARD_RTOL,
            atol=ENTROPY_BACKWARD_ATOL,
        )


@pytest.fixture(scope="module")
def nccl_process_group():
    import torch.distributed as dist

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("megatron.core.fusions.fused_cross_entropy")
    if not dist.is_nccl_available():
        pytest.skip("NCCL is required")

    created_process_group = False
    if dist.is_initialized():
        process_group = dist.group.WORLD
        if dist.get_backend(process_group) != "nccl":
            pytest.skip("legacy Megatron CUDA parity needs an NCCL process group")
    else:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(_free_port())
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
        created_process_group = True
        process_group = dist.group.WORLD

    yield process_group

    if created_process_group:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "with_entropy,entropy_has_grad",
    [
        pytest.param(False, False, id="without_entropy"),
        pytest.param(True, False, id="entropy_forward_only"),
        pytest.param(True, True, id="entropy_backward"),
    ],
)
@pytest.mark.parametrize("with_mask", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("chunk_size", [-1, 2], ids=["no_chunks", "chunks"])
def test_calculate_log_probs_and_entropy_matches_legacy_megatron_cuda(
    nccl_process_group,
    chunk_size: int,
    with_mask: bool,
    with_entropy: bool,
    entropy_has_grad: bool,
):
    process_group = nccl_process_group
    torch.cuda.set_device(0)
    device = torch.device("cuda", torch.cuda.current_device())
    logits = _full_logits().to(device=device).requires_grad_()
    tokens = torch.tensor([5, 0, 3, 2], dtype=torch.long, device=device)
    keep_mask = _keep_mask().to(device=device) if with_mask else None

    _assert_legacy_parity(
        process_group=process_group,
        device=device,
        logits=logits,
        tokens=tokens,
        keep_mask=keep_mask,
        chunk_size=chunk_size,
        with_entropy=with_entropy,
        entropy_has_grad=entropy_has_grad,
    )


def _tp2_worker(rank: int, world_size: int, master_port: int) -> None:
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        process_group = dist.group.WORLD
        device = torch.device("cuda", rank)
        full_logits = _full_logits().to(device=device)
        full_keep_mask = _keep_mask().to(device=device)
        tokens = torch.tensor([5, 0, 3, 2], dtype=torch.long, device=device)

        vocab_per_rank = full_logits.size(-1) // world_size
        vocab_start = rank * vocab_per_rank
        vocab_end = vocab_start + vocab_per_rank
        for chunk_size, with_mask, with_entropy, entropy_has_grad in PARITY_SCENARIOS:
            logits = full_logits[:, vocab_start:vocab_end].detach().clone().requires_grad_()
            keep_mask = full_keep_mask[:, vocab_start:vocab_end] if with_mask else None
            _assert_legacy_parity(
                process_group=process_group,
                device=device,
                logits=logits,
                tokens=tokens,
                keep_mask=keep_mask,
                chunk_size=chunk_size,
                with_entropy=with_entropy,
                entropy_has_grad=entropy_has_grad,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_calculate_log_probs_and_entropy_matches_legacy_megatron_cuda_tp2():
    pytest.importorskip("megatron.core.fusions.fused_cross_entropy")
    if torch.cuda.device_count() < 2:
        pytest.skip("TP=2 parity requires two CUDA devices")

    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_nccl_available():
        pytest.skip("NCCL is required")

    world_size = 2
    mp.spawn(
        _tp2_worker,
        args=(world_size, _free_port()),
        nprocs=world_size,
        join=True,
    )


def _check_sparse_replay(monkeypatch, tp_group=None, cp_group=None, allgather=False):
    from argparse import Namespace

    import _cp_dist_helpers  # noqa: F401
    import torch.distributed.nn  # noqa: F401

    from megatron.core import mpu
    from slime.backends.megatron_utils import loss

    tp_rank = tp_group.rank() if tp_group is not None else 0
    tp_size = tp_group.size() if tp_group is not None else 1
    cp_size = cp_group.size() if cp_group is not None else 1
    cp_rank = cp_group.rank() if cp_group is not None else 0
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: tp_rank, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: tp_group, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: cp_rank)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(mpu, "get_context_parallel_group", lambda: cp_group, raising=False)

    # Duplicate/invalid ids, forced targets (including empty spans), empty
    # samples and supports entirely on another tensor-parallel rank.
    supports = [[1, 1, 3000, -1, 4096], [], [3, 8], [3000], [3456, 123], [1, 34, 1]]
    ids, offsets = [], [0]
    for support in supports:
        ids.extend(support)
        offsets.append(len(ids))
    tokens = torch.tensor([10, 2300, 1, 7, 2321, 3000, 8, 3067], device="cuda")
    batch = dict(
        total_lengths=[8, 8, 8],
        response_lengths=[6, 0, 4],
        unconcat_tokens=[tokens, tokens, tokens],
        top_p_token_ids=[ids, [], torch.tensor(ids[: offsets[4]], dtype=torch.int32)],
        top_p_token_offsets=[offsets, [0], offsets[:5]],
    )
    torch.manual_seed(172 + cp_rank)
    source = 5 * torch.randn(1, 24 // cp_size, 4096, device="cuda")
    source[:, :, 3] = 1000
    source[:, :, 123] = -1000
    source = source.chunk(tp_size, dim=-1)[tp_rank].contiguous()
    build_mask = loss._build_topp_keep_mask
    seen = []

    def run(force_dense, entropy=True):
        def build(*args, **kwargs):
            if force_dense:
                kwargs["allow_sparse"] = False
            result = build_mask(*args, **kwargs)
            seen.append(isinstance(result, list))
            return result

        monkeypatch.setattr(loss, "_build_topp_keep_mask", build)
        logits = source.clone().requires_grad_()
        _, outputs = loss.get_log_probs_and_entropy(logits, args=args, with_entropy=entropy, **batch)
        logp = torch.cat(outputs["log_probs"])
        metric = torch.cat(outputs["entropy"]) if entropy else logp.new_empty(0)
        assert metric.requires_grad == (entropy and args.entropy_coef != 0)
        weights = torch.linspace(-1, 2, logp.numel(), device="cuda")
        objective = (weights * logp).sum() + args.entropy_coef * metric.sum()
        (grad,) = torch.autograd.grad(objective, logits)
        return logp.detach(), metric.detach(), grad

    for chunk, temperature, entropy, coef in ((-1, 1.0, False, 0), (5, 0.7, True, 0), (4, 1.2, True, 0.02)):
        args = Namespace(
            log_probs_chunk_size=chunk, rollout_temperature=temperature, entropy_coef=coef, allgather_cp=allgather
        )
        expected, actual = run(True, entropy), run(False, entropy)
        assert seen[-2:] == [False, coef == 0 and not torch.are_deterministic_algorithms_enabled()]
        for lhs, rhs in zip(actual, expected, strict=True):
            torch.testing.assert_close(lhs, rhs, atol=2e-6, rtol=2e-6)

    # Missing spans, dense replay, and deterministic training use the original path.
    args.entropy_coef = 0
    batch["top_p_token_offsets"][0] = offsets[:-1]
    run(False)
    batch["top_p_token_offsets"][0] = offsets
    batch["top_p_token_ids"][0] = [7] * 2048
    batch["top_p_token_offsets"][0] = [0] * 6 + [2048]
    run(False)
    batch["top_p_token_offsets"][0] = offsets
    batch["top_p_token_ids"][0] = ids
    args.deterministic_mode = True
    run(False)
    args.deterministic_mode = False
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    run(False)
    assert seen[-4:] == [False] * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sparse_top_p_replay_cuda(monkeypatch):
    _check_sparse_replay(monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_sparse_replay_matches_dense_reduction_for_small_tail_probabilities():
    from slime.utils.ppo_utils import calculate_sparse_replay_log_probs

    logits = torch.full((2, 131072), -17.0, device="cuda")
    logits[0, 0] = logits[1, 1] = 0
    logits.requires_grad_()
    indices = torch.arange(1, 1025, device="cuda")
    indices = torch.cat((indices, indices + logits.size(1)))
    tokens = torch.zeros(2, dtype=torch.long, device="cuda")
    actual = calculate_sparse_replay_log_probs(logits, tokens, indices, None)
    # Reducing only the selected columns changes the order of FP32 additions.
    # Require exact parity with the existing masked reduction over the whole shard.
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep[:, 1:1025] = True
    expected, _ = calculate_log_probs_and_entropy(logits, tokens, None, log_prob_keep_mask=keep)
    assert expected[0, 0] < 0
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_grad = torch.autograd.grad(actual.sum(), logits)[0]
    expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)


def _replay_worker(rank, master_port):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{master_port}")
    try:
        groups = [dist.new_group([r]) for r in range(2)]
        with pytest.MonkeyPatch.context() as patch:
            _check_sparse_replay(patch, tp_group=dist.group.WORLD)
        for allgather in (False, True):
            with pytest.MonkeyPatch.context() as patch:
                _check_sparse_replay(patch, tp_group=groups[rank], cp_group=dist.group.WORLD, allgather=allgather)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices are required")
def test_sparse_top_p_replay_tp2_and_cp2():
    if not torch.distributed.is_nccl_available():
        pytest.skip("NCCL is required")
    torch.multiprocessing.spawn(_replay_worker, args=(_free_port(),), nprocs=2, join=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
