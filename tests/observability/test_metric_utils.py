from math import comb

import pytest

from slime.observability.metric_utils import compute_pass_rate

NUM_GPUS = 0


@pytest.mark.parametrize("size", [2, 3, 8, 17, 64])
def test_pass_rate_matches_sampling_without_replacement(size):
    # Include unequal frequencies, zero successes, and all successes.
    successes = [*range(size + 1), 0, 1, 1, size]
    rewards = [float(i < c) for c in successes for i in range(size)]
    expected = {}
    for power in range(size.bit_length()):
        k = 2**power
        estimates = [1 - comb(size - c, k) / comb(size, k) for c in successes]
        expected[f"pass@{k}"] = sum(estimates) / len(estimates)
    assert compute_pass_rate(rewards, size) == pytest.approx(expected, abs=1e-12)
    assert compute_pass_rate(rewards, size, len(successes)) == pytest.approx(expected, abs=1e-12)
