import pytest

from slime.utils.misc import should_run_periodic_action


def test_periodic_action_cadence():
    assert should_run_periodic_action(0, None) is False
    assert should_run_periodic_action(0, 5) is False
    assert should_run_periodic_action(4, 5) is True
    assert should_run_periodic_action(9, 5) is True
    # Epoch boundary and final rollout still trigger.
    assert should_run_periodic_action(3, 100, num_rollout_per_epoch=4) is True
    assert should_run_periodic_action(9, 100, num_rollout=10) is True


@pytest.mark.parametrize("interval", [0, -1, -5])
def test_periodic_action_rejects_non_positive_interval(interval):
    # Zero used to raise ZeroDivisionError after the first training step,
    # and a negative interval silently acted like its absolute value.
    with pytest.raises(ValueError, match="interval must be positive"):
        should_run_periodic_action(0, interval)


def test_periodic_action_rejects_non_positive_epoch_length():
    with pytest.raises(ValueError, match="num_rollout_per_epoch must be positive"):
        should_run_periodic_action(0, 5, num_rollout_per_epoch=0)
