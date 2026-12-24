"""CPU and Gloo distributed parity tests for chunked LM-head log-prob and entropy."""

from __future__ import annotations

import ast
import os
import socket
import sys
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _cp_dist_helpers  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
from megatron.core import mpu

from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean, slice_with_cp
from slime.backends.megatron_utils.loss import (
    DeferredLMHead,
    get_log_probs_and_entropy,
    policy_loss_function,
    sft_loss_function,
)
from slime.utils.ppo_utils import calculate_linear_log_probs_and_entropy, calculate_log_probs_and_entropy

NUM_GPUS = 0


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _set_parallel(monkeypatch, *, cp_size: int = 1, cp_rank: int = 0, tp_rank: int = 0) -> None:
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: cp_size, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: cp_rank, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: tp_rank, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)


def _pack_local_hidden(
    per_sample_hidden: list[torch.Tensor],
    *,
    cp_size: int,
    cp_rank: int,
    allgather_cp: bool,
    tail_pad: int = 3,
) -> torch.Tensor:
    if cp_size == 1 and not allgather_cp:
        packed = torch.cat(per_sample_hidden, dim=0)
        if tail_pad:
            packed = F.pad(packed, (0, 0, 0, tail_pad))
        return packed

    if allgather_cp:
        global_stream = torch.cat(per_sample_hidden, dim=0)
        global_pad = (cp_size * 4 - global_stream.size(0) % (cp_size * 4)) % (cp_size * 4) + cp_size * tail_pad
        if global_pad:
            global_stream = F.pad(global_stream, (0, 0, 0, global_pad))
        return global_stream.chunk(cp_size, dim=0)[cp_rank].contiguous()

    # Zigzag CP per sample, plus global tail padding.
    old_size = mpu.get_context_parallel_world_size
    old_rank = mpu.get_context_parallel_rank
    mpu.get_context_parallel_world_size = lambda: cp_size
    mpu.get_context_parallel_rank = lambda: cp_rank
    try:
        chunks = [slice_with_cp(h, 0.0) for h in per_sample_hidden]
    finally:
        mpu.get_context_parallel_world_size = old_size
        mpu.get_context_parallel_rank = old_rank
    packed = torch.cat(chunks, dim=0)
    if tail_pad:
        packed = F.pad(packed, (0, 0, 0, tail_pad))
    return packed


@pytest.mark.unit
@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("with_entropy_grad", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_linear_chunking_retains_only_caller_inputs_without_vocab_buffers(
    with_mask: bool,
    with_entropy_grad: bool,
    use_bias: bool,
):
    torch.manual_seed(17)
    hidden = torch.randn(11, 8, requires_grad=True)
    weight = torch.randn(19, 8, requires_grad=True)
    bias = torch.randn(19, requires_grad=True) if use_bias else None
    tokens = torch.arange(11) % 19
    keep_mask = torch.rand(11, 19) > 0.45 if with_mask else None

    inputs = [hidden, weight, tokens]
    if bias is not None:
        inputs.append(bias)
    if keep_mask is not None:
        inputs.append(keep_mask)
    input_storages = {tensor.untyped_storage().data_ptr() for tensor in inputs}
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        log_probs, entropy = calculate_linear_log_probs_and_entropy(
            hidden,
            weight,
            bias,
            tokens,
            None,
            with_entropy=True,
            with_entropy_grad=with_entropy_grad,
            chunk_size=3,
            log_prob_keep_mask=keep_mask,
            temperature=0.8,
        )

    assert saved
    assert all(
        tensor.untyped_storage().data_ptr() in input_storages or tensor.numel() <= hidden.size(0) for tensor in saved
    )
    assert entropy is not None and entropy.requires_grad == with_entropy_grad
    loss = log_probs.sum() + (entropy.sum() if with_entropy_grad else 0.0)
    loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    if bias is not None:
        assert bias.grad is not None and torch.isfinite(bias.grad).all()


@pytest.mark.unit
@pytest.mark.parametrize("chunk_size", [1, 2, 5, 32])
@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("with_entropy,entropy_grad", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("output_dtype", [None, torch.float32])
def test_calculate_linear_log_probs_and_entropy_matches_dense_reference(
    chunk_size: int,
    with_mask: bool,
    with_entropy: bool,
    entropy_grad: bool,
    temperature: float,
    use_bias: bool,
    output_dtype: torch.dtype | None,
):
    torch.manual_seed(23)
    n, h, v = 7, 6, 13
    hidden = torch.randn(n, h, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(v, h, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(v, dtype=torch.float32, requires_grad=True) if use_bias else None
    tokens = torch.tensor([12, 0, 5, 3, 11, 2, 8], dtype=torch.long)
    keep_mask = (torch.rand(n, v) > 0.5) if with_mask else None

    log_probs, entropy = calculate_linear_log_probs_and_entropy(
        hidden,
        weight,
        bias,
        tokens,
        None,
        with_entropy=with_entropy,
        with_entropy_grad=entropy_grad,
        chunk_size=chunk_size,
        log_prob_keep_mask=keep_mask,
        temperature=temperature,
        output_dtype=output_dtype,
    )

    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    ref_bias = bias.detach().clone().requires_grad_() if bias is not None else None
    ref_logits = F.linear(ref_hidden, ref_weight, ref_bias).float() / temperature
    ref_log_probs, ref_entropy = calculate_log_probs_and_entropy(
        ref_logits,
        tokens,
        None,
        with_entropy=with_entropy,
        with_entropy_grad=entropy_grad,
        chunk_size=-1,
        log_prob_keep_mask=keep_mask,
    )

    torch.testing.assert_close(log_probs, ref_log_probs, rtol=1e-6, atol=1e-6)
    if with_entropy:
        torch.testing.assert_close(entropy, ref_entropy, rtol=1e-6, atol=1e-6)
    else:
        assert entropy is None

    lp_w = torch.linspace(-0.8, 1.3, steps=n)
    ent_w = torch.linspace(0.4, -0.9, steps=n)
    loss = (log_probs.squeeze(-1) * lp_w).sum() + ((entropy * ent_w).sum() if entropy_grad else 0.0)
    ref_loss = (ref_log_probs.squeeze(-1) * lp_w).sum() + ((ref_entropy * ent_w).sum() if entropy_grad else 0.0)
    loss.backward()
    ref_loss.backward()

    torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(weight.grad, ref_weight.grad, rtol=1e-5, atol=1e-6)
    if bias is not None:
        torch.testing.assert_close(bias.grad, ref_bias.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("empty_rows", [True, False])
def test_linear_backward_supports_megatron_main_grad_accumulation(empty_rows: bool):
    torch.manual_seed(31)
    n = 0 if empty_rows else 5
    hidden = torch.randn(n, 4, dtype=torch.float32, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(9, 4, dtype=torch.float32))
    bias = torch.nn.Parameter(torch.randn(9, dtype=torch.float32))
    initial_main_w = torch.full_like(weight, 0.25)
    initial_main_b = torch.full_like(bias, -0.5)
    weight.main_grad = initial_main_w.clone()
    weight.grad_added_to_main_grad = False
    bias.main_grad = initial_main_b.clone()
    bias.grad_added_to_main_grad = False

    tokens = torch.arange(n, dtype=torch.long) % 9
    log_probs, entropy = calculate_linear_log_probs_and_entropy(
        hidden,
        weight,
        bias,
        tokens,
        None,
        with_entropy=True,
        with_entropy_grad=True,
        chunk_size=2,
        temperature=0.9,
    )
    loss = log_probs.sum() + entropy.sum()
    loss.backward()

    assert weight.grad_added_to_main_grad is True
    assert bias.grad_added_to_main_grad is True
    assert weight.grad is not None and torch.count_nonzero(weight.grad).item() == 0
    assert bias.grad is not None and torch.count_nonzero(bias.grad).item() == 0

    if empty_rows:
        torch.testing.assert_close(weight.main_grad, initial_main_w)
        torch.testing.assert_close(bias.main_grad, initial_main_b)
        assert hidden.grad is not None and hidden.grad.shape == (0, 4)
    else:
        ref_hidden = hidden.detach().clone().requires_grad_()
        ref_weight = weight.detach().clone().requires_grad_()
        ref_bias = bias.detach().clone().requires_grad_()
        ref_logits = F.linear(ref_hidden, ref_weight, ref_bias) / 0.9
        ref_lp, ref_ent = calculate_log_probs_and_entropy(
            ref_logits, tokens, None, with_entropy=True, with_entropy_grad=True
        )
        (ref_lp.sum() + ref_ent.sum()).backward()
        torch.testing.assert_close(weight.main_grad - initial_main_w, ref_weight.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(bias.main_grad - initial_main_b, ref_bias.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1), (4, 0), (4, 2), (4, 3)])
@pytest.mark.parametrize("response_lengths", [[4, 1, 5], [1, 0, 3], [0, 0, 0]])
@pytest.mark.parametrize("with_top_p", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 0.75])
def test_deferred_get_log_probs_and_entropy_matches_dense_across_cp_and_top_p(
    monkeypatch,
    cp_size: int,
    cp_rank: int,
    response_lengths: list[int],
    with_top_p: bool,
    temperature: float,
):
    _set_parallel(monkeypatch, cp_size=cp_size, cp_rank=cp_rank)
    torch.manual_seed(41 + cp_rank)
    total_lengths = [9, 6, 8]
    vocab, hidden_dim = 16, 6
    tokens = [torch.randint(0, vocab, (length,)) for length in total_lengths]
    sample_hidden = [torch.randn(length, hidden_dim) for length in total_lengths]
    local_hidden = _pack_local_hidden(sample_hidden, cp_size=cp_size, cp_rank=cp_rank, allgather_cp=False, tail_pad=5)

    top_p_kwargs = {}
    if with_top_p:
        top_p_ids, top_p_offsets = [], []
        for r_len in response_lengths:
            ids, offsets = [], [0]
            for pos in range(r_len):
                support = [(pos * 3 + 1) % vocab, (pos * 5 + 2) % vocab, (pos * 7 + 4) % vocab]
                ids.extend(support)
                offsets.append(len(ids))
            top_p_ids.append(ids)
            top_p_offsets.append(offsets)
        top_p_kwargs = {"top_p_token_ids": top_p_ids, "top_p_token_offsets": top_p_offsets}

    args = Namespace(
        rollout_temperature=temperature,
        allgather_cp=False,
        log_probs_chunk_size=2,
        entropy_coef=0.05,
    )

    h_def = local_hidden.unsqueeze(1).detach().clone().requires_grad_()
    w_def = torch.randn(vocab, hidden_dim, requires_grad=True)
    b_def = torch.randn(vocab, requires_grad=True)

    h_ref = h_def.detach().clone().requires_grad_()
    w_ref = w_def.detach().clone().requires_grad_()
    b_ref = b_def.detach().clone().requires_grad_()

    _, actual = get_log_probs_and_entropy(
        h_def[:1, :1, :1],
        args=args,
        unconcat_tokens=tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=True,
        deferred_lm_head=DeferredLMHead(hidden_states=h_def, weight=w_def, bias=b_def),
        **top_p_kwargs,
    )
    dense_logits = F.linear(h_ref, w_ref, b_ref).transpose(0, 1).contiguous()
    _, expected = get_log_probs_and_entropy(
        dense_logits,
        args=args,
        unconcat_tokens=tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=True,
        **top_p_kwargs,
    )

    for a_lp, e_lp, a_ent, e_ent in zip(
        actual["log_probs"], expected["log_probs"], actual["entropy"], expected["entropy"], strict=True
    ):
        torch.testing.assert_close(a_lp, e_lp, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a_ent, e_ent, rtol=1e-5, atol=1e-6)

    actual_loss = sum(
        ((i + 1) * lp.sum() + 0.3 * ent.sum())
        for i, (lp, ent) in enumerate(zip(actual["log_probs"], actual["entropy"], strict=True))
    )
    expected_loss = sum(
        ((i + 1) * lp.sum() + 0.3 * ent.sum())
        for i, (lp, ent) in enumerate(zip(expected["log_probs"], expected["entropy"], strict=True))
    )
    if sum(lp.numel() for lp in actual["log_probs"]) == 0:
        actual_loss = actual_loss + 0.0 * sum(lp.sum() for lp in actual["log_probs"])
        expected_loss = expected_loss + 0.0 * dense_logits.sum()
    actual_loss.backward()
    expected_loss.backward()

    torch.testing.assert_close(h_def.grad, h_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(w_def.grad, w_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(b_def.grad, b_ref.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("loss_kind", ["policy", "sft"])
def test_policy_and_sft_loss_functions_match_dense_with_deferred_lm_head(monkeypatch, loss_kind: str):
    _set_parallel(monkeypatch, cp_size=1, cp_rank=0)
    torch.manual_seed(53)
    total_lengths = [7, 6]
    response_lengths = [3, 2]
    vocab, hidden_dim = 14, 5
    tokens = [torch.randint(0, vocab, (t,)) for t in total_lengths]
    loss_masks = [torch.tensor([1.0, 0.0, 1.0]), torch.tensor([1.0, 1.0])]
    mask_sums = [torch.tensor(2.0), torch.tensor(2.0)]
    rollout_lp = [torch.randn(r) - 1.5 for r in response_lengths]

    local_hidden = _pack_local_hidden(
        [torch.randn(t, hidden_dim) for t in total_lengths],
        cp_size=1,
        cp_rank=0,
        allgather_cp=False,
        tail_pad=4,
    )
    h_def = local_hidden.unsqueeze(1).detach().clone().requires_grad_()
    w_def = torch.randn(vocab, hidden_dim, requires_grad=True)
    h_ref = h_def.detach().clone().requires_grad_()
    w_ref = w_def.detach().clone().requires_grad_()

    args = Namespace(
        pg_loss_type=None,
        use_score_centering=False,
        use_rollout_logprobs=True,
        rollout_temperature=0.8,
        rollout_top_p=1.0,
        allgather_cp=False,
        log_probs_chunk_size=2,
        entropy_coef=0.02,
        use_opsm=False,
        advantage_estimator="grpo",
        eps_clip=0.2,
        eps_clip_high=0.28,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        use_tis=False,
        use_kl_loss=False,
        calculate_per_token_loss=False,
        custom_pg_loss_reducer_function_path=None,
    )
    base_batch = {
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "unconcat_tokens": tokens,
        "loss_masks": loss_masks,
        "rollout_mask_sums": mask_sums,
        "rollout_log_probs": rollout_lp,
        "advantages": [torch.tensor([1.2, -0.5, 0.8]), torch.tensor([-1.1, 0.4])],
    }
    reducer = get_sum_of_sample_mean(total_lengths, response_lengths, loss_masks, mask_sums)
    fn = policy_loss_function if loss_kind == "policy" else sft_loss_function

    def_batch = {**base_batch, "_deferred_lm_head": DeferredLMHead(hidden_states=h_def, weight=w_def)}
    loss_def, metrics_def = fn(args, def_batch, h_def[:1, :1, :1], reducer)

    dense_logits = F.linear(h_ref, w_ref).transpose(0, 1).contiguous()
    loss_ref, metrics_ref = fn(args, dict(base_batch), dense_logits, reducer)

    torch.testing.assert_close(loss_def, loss_ref, rtol=1e-5, atol=1e-6)
    for key in metrics_ref:
        torch.testing.assert_close(metrics_def[key], metrics_ref[key], rtol=1e-5, atol=1e-6)

    loss_def.backward()
    loss_ref.backward()
    torch.testing.assert_close(h_def.grad, h_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(w_def.grad, w_ref.grad, rtol=1e-5, atol=1e-6)


def _distributed_tp_cp_worker(
    rank: int,
    tp_size: int,
    cp_size: int,
    sequence_parallel: bool,
    allgather_cp: bool,
    master_port: int,
) -> None:
    import torch.distributed as dist

    torch.set_num_threads(1)
    world_size = tp_size * cp_size
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        cp_rank = rank // tp_size
        tp_rank = rank % tp_size
        tp_groups = [dist.new_group(ranks=list(range(c * tp_size, (c + 1) * tp_size))) for c in range(cp_size)]
        cp_groups = [dist.new_group(ranks=[c * tp_size + t for c in range(cp_size)]) for t in range(tp_size)]
        tp_group = tp_groups[cp_rank]
        cp_group = cp_groups[tp_rank]

        mpu.get_context_parallel_world_size = lambda: cp_size
        mpu.get_context_parallel_rank = lambda: cp_rank
        mpu.get_context_parallel_group = lambda: cp_group
        mpu.get_tensor_model_parallel_rank = lambda: tp_rank
        mpu.get_tensor_model_parallel_group = lambda: tp_group

        torch.manual_seed(101)
        total_lengths = [8, 6]
        response_lengths = [3, 1]
        vocab, hidden_dim = 12, 4
        vocab_local = vocab // tp_size
        v_start, v_end = tp_rank * vocab_local, (tp_rank + 1) * vocab_local

        tokens = [torch.randint(0, vocab, (t,)) for t in total_lengths]
        full_weight = torch.randn(vocab, hidden_dim)
        full_bias = torch.randn(vocab)
        sample_hidden = [torch.randn(t, hidden_dim) for t in total_lengths]

        local_full_hidden = _pack_local_hidden(
            sample_hidden,
            cp_size=cp_size,
            cp_rank=cp_rank,
            allgather_cp=allgather_cp,
            tail_pad=4,
        )
        assert local_full_hidden.size(0) % tp_size == 0
        if sequence_parallel:
            sp_input = local_full_hidden.chunk(tp_size, dim=0)[tp_rank].unsqueeze(1).detach().clone().requires_grad_()
        else:
            sp_input = local_full_hidden.unsqueeze(1).detach().clone().requires_grad_()

        w_def = full_weight[v_start:v_end].detach().clone().requires_grad_()
        b_def = full_bias[v_start:v_end].detach().clone().requires_grad_()

        args = Namespace(
            rollout_temperature=0.85,
            allgather_cp=allgather_cp,
            log_probs_chunk_size=2,
            entropy_coef=0.1,
        )
        top_p_ids = [[0, 3, 7, 11, 1, 5, 2, 8, 10], [4, 6, 9]]
        top_p_offsets = [[0, 4, 6, 9], [0, 3]]

        _, actual = get_log_probs_and_entropy(
            sp_input[:1, :1, :1],
            args=args,
            unconcat_tokens=tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=True,
            top_p_token_ids=top_p_ids,
            top_p_token_offsets=top_p_offsets,
            deferred_lm_head=DeferredLMHead(
                hidden_states=sp_input,
                weight=w_def,
                bias=b_def,
                sequence_parallel=sequence_parallel,
            ),
        )

        # Reference dense forward/backward on the same TP + CP shard.
        ref_full_hidden = local_full_hidden.unsqueeze(1).detach().clone().requires_grad_()
        w_ref = full_weight[v_start:v_end].detach().clone().requires_grad_()
        b_ref = full_bias[v_start:v_end].detach().clone().requires_grad_()
        dense_local_logits = F.linear(ref_full_hidden, w_ref, b_ref).transpose(0, 1).contiguous()
        _, expected = get_log_probs_and_entropy(
            dense_local_logits,
            args=args,
            unconcat_tokens=tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=True,
            top_p_token_ids=top_p_ids,
            top_p_token_offsets=top_p_offsets,
        )

        for a_lp, e_lp, a_ent, e_ent in zip(
            actual["log_probs"], expected["log_probs"], actual["entropy"], expected["entropy"], strict=True
        ):
            torch.testing.assert_close(a_lp, e_lp, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(a_ent, e_ent, rtol=1e-5, atol=1e-6)

        loss_a = sum(
            (lp.sum() + 0.25 * ent.sum()) for lp, ent in zip(actual["log_probs"], actual["entropy"], strict=True)
        )
        loss_e = sum(
            (lp.sum() + 0.25 * ent.sum()) for lp, ent in zip(expected["log_probs"], expected["entropy"], strict=True)
        )
        if allgather_cp and cp_size > 1:
            loss_e = loss_e + 0.0 * dense_local_logits.sum()
        loss_a.backward()
        loss_e.backward()

        expected_hidden_grad = ref_full_hidden.grad.clone()
        if tp_size > 1:
            dist.all_reduce(expected_hidden_grad, op=dist.ReduceOp.SUM, group=tp_group)
        if sequence_parallel:
            expected_hidden_grad = expected_hidden_grad.chunk(tp_size, dim=0)[tp_rank]

        torch.testing.assert_close(sp_input.grad, expected_hidden_grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(w_def.grad, w_ref.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(b_def.grad, b_ref.grad, rtol=1e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.parametrize(
    "tp_size,cp_size,sequence_parallel,allgather_cp",
    [
        pytest.param(2, 1, False, False, id="tp2_nosp_cp1"),
        pytest.param(2, 1, True, False, id="tp2_sp_cp1"),
        pytest.param(2, 2, True, False, id="tp2_sp_zigzag_cp2"),
        pytest.param(2, 2, True, True, id="tp2_sp_allgather_cp2"),
    ],
)
def test_deferred_lm_head_distributed_tp_sp_cp_parity(
    tp_size: int,
    cp_size: int,
    sequence_parallel: bool,
    allgather_cp: bool,
):
    import torch.multiprocessing as mp

    world_size = tp_size * cp_size
    mp.spawn(
        _distributed_tp_cp_worker,
        args=(tp_size, cp_size, sequence_parallel, allgather_cp, _free_port()),
        nprocs=world_size,
        join=True,
    )


def _load_defer_helpers():
    import dataclasses

    class _StubLinearForLastLayer(torch.nn.Linear):
        pass

    path = Path(__file__).resolve().parents[1] / "slime" / "backends" / "megatron_utils" / "model.py"
    tree = ast.parse(path.read_text())
    wanted = {"_DeferredLMHeadSlot", "_resolve_deferrable_output_layer", "_maybe_defer_lm_head"}
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    namespace = {
        "Namespace": Namespace,
        "torch": torch,
        "dataclasses": dataclasses,
        "contextmanager": contextmanager,
        "DeferredLMHead": DeferredLMHead,
        "LinearForLastLayer": _StubLinearForLastLayer,
        "get_log_probs_and_entropy": get_log_probs_and_entropy,
    }
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


class _FakeOutputLayer(torch.nn.Module):
    def __init__(self, hidden_size: int = 4, vocab_size: int = 10, *, sequence_parallel: bool = True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab_size, hidden_size))
        self.bias = None
        self.sequence_parallel = sequence_parallel
        self.gather_output = False
        self.skip_bias_add = False
        self.output_dtype = None
        self.forward_calls = 0

    def forward(self, input_: torch.Tensor, weight: torch.Tensor | None = None, runtime_gather_output=None):
        self.forward_calls += 1
        w = weight if weight is not None else self.weight
        return F.linear(input_, w, self.bias), None


@pytest.mark.unit
def test_maybe_defer_lm_head_captures_and_restores_across_gpt_and_vlm_wrappers():
    helpers = _load_defer_helpers()
    maybe_defer = helpers["_maybe_defer_lm_head"]

    inner_lm = SimpleNamespace(
        post_process=True,
        config=SimpleNamespace(),
        output_layer=_FakeOutputLayer(),
        share_embeddings_and_output_weights=False,
    )
    vlm_wrapped = SimpleNamespace(module=SimpleNamespace(module=SimpleNamespace(language_model=inner_lm)))
    batch = {"total_lengths": [6, 5], "response_lengths": [2, 3]}
    args = Namespace(
        log_probs_chunk_size=4,
        loss_type="policy_loss",
        use_score_centering=False,
        enable_mtp_training=False,
    )

    orig_forward = inner_lm.output_layer.forward
    hidden = torch.randn(5, 1, 4, dtype=torch.bfloat16, requires_grad=True)
    with maybe_defer(args, vlm_wrapped, batch=batch, for_training=True) as slot:
        anchor, extra = inner_lm.output_layer.forward(hidden)
        assert anchor.shape == (1, 1, 1) and anchor.dtype == torch.float32
        assert extra is None
        assert inner_lm.output_layer.forward_calls == 0

    assert inner_lm.output_layer.forward == orig_forward
    assert slot.value is not None
    assert slot.value.hidden_states is hidden
    assert slot.value.weight is inner_lm.output_layer.weight
    assert slot.value.sequence_parallel is True

    # Guard conditions must disable deferral cleanly and leave output_layer untouched.
    for disabled_kwargs in (
        {"args": Namespace(**{**vars(args), "log_probs_chunk_size": -1}), "for_training": True},
        {"args": Namespace(**{**vars(args), "use_score_centering": True}), "for_training": True},
        {"args": Namespace(**{**vars(args), "enable_mtp_training": True}), "for_training": True},
        {"args": Namespace(**{**vars(args), "loss_type": "custom_loss"}), "for_training": True},
        {"args": args, "for_training": False, "callback": lambda *a, **kw: None},
    ):
        with maybe_defer(
            disabled_kwargs["args"],
            vlm_wrapped,
            batch=batch,
            for_training=disabled_kwargs["for_training"],
            callback=disabled_kwargs.get("callback"),
        ) as disabled_slot:
            logits, _ = inner_lm.output_layer.forward(hidden.float())
            assert logits.shape == (5, 1, 10)
        assert disabled_slot.value is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
