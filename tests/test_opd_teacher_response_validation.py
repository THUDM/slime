from types import SimpleNamespace

import pytest
import torch

from slime.rollout.on_policy_distillation import post_process_rewards
from slime.utils.types import Sample

NUM_GPUS = 0


def _sample(entries, response_length=2):
    return Sample(
        tokens=[1, 2, 3, 4],
        response_length=response_length,
        reward={"meta_info": {"input_token_logprobs": entries}},
    )


_VALID_ENTRIES = [[None, 1, None], [-0.3, 2, None], [-0.4, 3, None], [-0.5, 4, None]]


def test_teacher_response_suffix_is_preserved():
    sample = _sample(_VALID_ENTRIES)
    raw_rewards, rewards = post_process_rewards(SimpleNamespace(reward_key=None), [sample])
    assert raw_rewards == rewards == [0.0]
    torch.testing.assert_close(sample.teacher_log_probs, torch.tensor([-0.4, -0.5], dtype=torch.float32))


@pytest.mark.parametrize(
    "invalid",
    [
        _VALID_ENTRIES[:2],
        [*_VALID_ENTRIES[:3], [-0.5, 9, None]],
        [*_VALID_ENTRIES[:3], [float("nan"), 4, None]],
        [*_VALID_ENTRIES[:3], [float("-inf"), 4, None]],
        [*_VALID_ENTRIES[:3], [-1e100, 4, None]],
    ],
    ids=["short", "wrong-token", "nan", "inf", "float32-overflow"],
)
def test_invalid_teacher_response_is_rejected_before_assignment(invalid):
    samples = [_sample(_VALID_ENTRIES), _sample(invalid)]
    with pytest.raises(ValueError):
        post_process_rewards(SimpleNamespace(reward_key=None), samples)
    assert all(sample.teacher_log_probs is None for sample in samples)
