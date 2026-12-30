"""CPU coverage for restart and checkpoint weight-version reads."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from ray.exceptions import ActorDiedError, GetTimeoutError

from slime.ray import serving

NUM_GPUS = 0


def _cluster(monkeypatch, count):
    cluster = object.__new__(serving.ServingCluster.__ray_metadata__.modified_class)
    cluster.args = SimpleNamespace(rollout_health_check_timeout=5)
    engines = [Mock() for _ in range(count)]
    cluster.servers = {"model": SimpleNamespace(update_weights=True, engines=[None, *engines])}
    refs = [engine.get_weight_version.remote.return_value for engine in engines]
    ray = Mock()
    monkeypatch.setattr(serving, "ray", ray)
    return cluster, refs, ray


@pytest.mark.parametrize(
    "replies, pending, expected",
    [
        (["7", ActorDiedError()], 0, 7),
        (["9", RuntimeError("engine failed"), "12", "2"], 0, 12),
        (["4"], 1, 4),
        ([ActorDiedError()], 0, None),
        ([ActorDiedError()], 1, None),
        ([], 2, None),
        (["none", None, "3"], 0, 3),
        (["none", None], 0, 0),
        ([None], 0, 0),
    ],
)
def test_restart_uses_highest_available_version(monkeypatch, caplog, replies, pending, expected):
    cluster, refs, ray = _cluster(monkeypatch, len(replies) + pending)
    ready = refs[pending:]
    ray.wait.return_value = ready, refs[:pending]
    ray.get.side_effect = replies

    version = cluster.get_weight_version(allow_inconsistent=True)

    assert version == expected
    if expected is None:
        assert (version or 0) == 0  # RolloutManager.attach_training
    ray.wait.assert_called_once_with(refs, num_returns=len(refs), timeout=5)
    assert ray.get.call_args_list == [call(ref, timeout=0) for ref in ready]
    if pending:
        assert "Timed out" in caplog.text
    if any(isinstance(reply, Exception) for reply in replies):
        assert "Failed to read" in caplog.text


def test_restart_without_engines_skips_ray(monkeypatch):
    cluster, _, ray = _cluster(monkeypatch, 0)
    assert cluster.get_weight_version(allow_inconsistent=True) is None
    ray.wait.assert_not_called()
    ray.get.assert_not_called()


@pytest.mark.parametrize(
    "reply, error",
    [
        (ActorDiedError(), ActorDiedError),
        (GetTimeoutError(), GetTimeoutError),
        (["none", "none"], RuntimeError),
        (["3", "4"], RuntimeError),
    ],
)
def test_checkpoint_rejects_unavailable_or_invalid_versions(monkeypatch, reply, error):
    cluster, refs, ray = _cluster(monkeypatch, 2)
    ray.get.side_effect = [reply]
    with pytest.raises(error):
        cluster.get_weight_version()
    ray.get.assert_called_once_with(refs, timeout=5)
    ray.wait.assert_not_called()


@pytest.mark.parametrize("versions, expected", [([], None), (["7", "7"], 7)])
def test_checkpoint_returns_consistent_version(monkeypatch, versions, expected):
    cluster, refs, ray = _cluster(monkeypatch, len(versions))
    ray.get.return_value = versions
    assert cluster.get_weight_version() == expected
    ray.get.assert_called_once_with(refs, timeout=5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
