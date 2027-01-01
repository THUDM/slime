"""Default GRPO rewards reject aborted and unrewarded samples before tensor conversion."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slime.data.batch_builder import BatchBuilder  # noqa: E402
from slime.utils.types import Sample  # noqa: E402

NUM_GPUS = 0

_ABORT_MSG = "must not reach training"


def builder(**overrides):
    args = dict(
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=False,
        n_samples_per_prompt=2,
        rollout_batch_size=2,
        reward_key=None,
    )
    return BatchBuilder(SimpleNamespace(**(args | overrides)))


def test_completed_numeric_rewards_stay_tensor_compatible():
    samples = [
        Sample(status=Sample.Status.COMPLETED, reward=1.0),
        Sample(status=Sample.Status.COMPLETED, reward=0.0),
    ]
    raw, normalized = builder(rollout_batch_size=1)._post_process_rewards(samples)

    assert raw == [1.0, 0.0]
    assert normalized == pytest.approx([0.5, -0.5])
    assert all(type(value) is float for value in [*raw, *normalized])
    assert torch.tensor(raw).tolist() == [1.0, 0.0]
    assert torch.tensor(normalized).tolist() == pytest.approx([0.5, -0.5])


def test_aborted_sample_with_none_reward_is_rejected():
    samples = [Sample(status=Sample.Status.ABORTED, reward=None)]
    with pytest.raises(ValueError, match=_ABORT_MSG):
        builder()._post_process_rewards(samples)


def test_completed_sample_with_none_reward_is_rejected():
    samples = [Sample(status=Sample.Status.COMPLETED, reward=None)]
    with pytest.raises(ValueError, match=_ABORT_MSG):
        builder()._post_process_rewards(samples)


def test_custom_post_process_owns_aborted_samples():
    seen = {}

    def custom(args, samples):
        seen["args"] = args
        seen["samples"] = samples
        return ["custom-raw"], ["custom-reward"]

    built = builder()
    built.custom_reward_post_process_func = custom
    aborted = Sample(status=Sample.Status.ABORTED, reward=None)

    assert built._post_process_rewards([aborted]) == (["custom-raw"], ["custom-reward"])
    assert seen["args"] is built.args
    assert seen["samples"] == [aborted]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
