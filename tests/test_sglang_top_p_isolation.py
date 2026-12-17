"""Replay in one row must preserve the original logprobs of other rows."""

import pytest
import torch

NUM_GPUS = 0


@pytest.mark.parametrize("on_policy", [False, True])
def test_mixed_replay_preserves_base_logprobs(on_policy):
    from sglang.srt.layers.utils.top_p import renorm_logprob_over_top_p
    from sglang.srt.sampling.sampling_params import TOP_K_ALL

    logits = torch.tensor([[1.23, 0.71, -0.77, -1.72]] * 3)
    probs = torch.softmax(logits / 0.7, dim=-1)
    if on_policy:
        base = torch.log_softmax((logits.bfloat16() / 0.7).bfloat16(), dim=-1)
    else:
        base = torch.log_softmax(logits / 0.7, dim=-1)
    original = base.clone()

    # Row 0 opts out, row 1 requests replay, row 2 has no active truncation.
    result = renorm_logprob_over_top_p(
        probs=probs,
        top_ks=torch.full((3,), TOP_K_ALL),
        top_ps=torch.tensor([0.8, 0.8, 1.0]),
        min_ps=torch.zeros(3),
        need_top_p_sampling=True,
        need_min_p_sampling=False,
        request_mask=torch.tensor([False, True, True]),
        force_keep_token_ids=torch.tensor([0, 1, 2]),
        base_logprobs=base,
    )
    torch.testing.assert_close(result[[0, 2]].float(), original[[0, 2]].float(), rtol=0, atol=0)
    torch.testing.assert_close(result[1, :2], torch.log_softmax(logits[1, :2] / 0.7, dim=-1))
    assert torch.isneginf(result[1, 2:]).all()
    assert torch.equal(base, original)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
