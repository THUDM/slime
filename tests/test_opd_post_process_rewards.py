"""CPU unit tests for ``slime.rollout.on_policy_distillation``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from slime.rollout.on_policy_distillation import post_process_rewards
from slime.utils.types import Sample


NUM_GPUS = 0


def _make_sample(prompt_len: int, response_len: int, start_lp: float = -0.1) -> tuple[Sample, list[float]]:
    total = prompt_len + response_len
    token_lps = [round(start_lp - 0.1 * i, 4) for i in range(total)]
    input_token_logprobs = [(None, 100)] + [(lp, 100 + i + 1) for i, lp in enumerate(token_lps[1:])]
    sample = Sample(
        tokens=[100 + i for i in range(total)],
        response_length=response_len,
        reward={"meta_info": {"input_token_logprobs": input_token_logprobs}},
    )
    expected = [] if response_len <= 0 else token_lps[-response_len:]
    return sample, expected


@pytest.mark.unit
def test_opd_zero_response_length_returns_empty_teacher_logprobs():
    sample, _ = _make_sample(prompt_len=5, response_len=0)
    raw, shaped = post_process_rewards(SimpleNamespace(reward_key=None), [sample])

    assert raw == [0.0]
    assert shaped == [0.0]
    assert sample.teacher_log_probs.dtype == torch.float32
    assert sample.teacher_log_probs.shape == (0,)


@pytest.mark.unit
def test_opd_mixed_batch_preserves_positive_and_zero_response_slices():
    specs = [(4, 2, -0.1), (6, 0, -0.2), (3, 3, -0.3)]
    built = [_make_sample(*spec) for spec in specs]
    samples = [s for s, _ in built]

    raw, shaped = post_process_rewards(SimpleNamespace(reward_key=None), samples)

    assert raw == [0.0, 0.0, 0.0]
    assert shaped == [0.0, 0.0, 0.0]
    for sample, (_, expected) in zip(samples, built, strict=True):
        assert sample.teacher_log_probs.dtype == torch.float32
        torch.testing.assert_close(
            sample.teacher_log_probs,
            torch.tensor(expected, dtype=torch.float32),
            rtol=0.0,
            atol=1e-6,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
