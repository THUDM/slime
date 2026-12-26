from argparse import Namespace
from types import SimpleNamespace

import pytest

from slime.backends.megatron_utils.server import megatron_server

NUM_GPUS = 0


class _LoopDied(Exception):
    """Stands in for the death of the DP loop task's worker process."""


class _StopLoop(Exception):
    """Ends the otherwise endless DP loop once the test has what it needs."""


def _manager():
    manager = megatron_server.SampleManager.__ray_metadata__.modified_class(Namespace(), None)
    manager.set_train_parallel_config({})
    return manager


class _ManagerHandle:
    """Run SampleManager calls synchronously, as the single-threaded Ray actor would."""

    def __init__(self, manager, stop_after_saves):
        self.manager = manager
        self.stop_after_saves = stop_after_saves
        self.saves = 0

    def __getattr__(self, name):
        """Expose SampleManager methods through `.remote(...)` and stop the loop after the target save count."""
        method = getattr(self.manager, name)
        if name == "save_log_probs":

            def save(*args):
                self.saves += 1
                return method(*args)

            return SimpleNamespace(remote=save)
        if name == "get_input_data":

            def get_input_data(*args):
                if self.saves >= self.stop_after_saves:
                    raise _StopLoop
                return method(*args)

            return SimpleNamespace(remote=get_input_data)
        return SimpleNamespace(remote=method)


def _compute_logp(rollout_data_ref):
    # Teacher log-probs derived from the request's own tokens, so each answer shows which input it came from.
    tokens = rollout_data_ref[0].inner["tokens"][0]
    return {"dp_rank": 0, "log_prob": [float(token) for token in tokens[1:]]}


def _run_loop_attempt(monkeypatch, handle, dies):
    """Run one Ray attempt of the real DP loop task; it dies in its first collection stage or stops after saves."""

    def wait(refs, num_returns, timeout):
        if dies:
            raise _LoopDied
        return refs, []

    monkeypatch.setattr(megatron_server.ray, "put", lambda value: value)
    monkeypatch.setattr(megatron_server.ray, "get", lambda value: value)
    monkeypatch.setattr(megatron_server.ray, "wait", wait)
    actor = SimpleNamespace(compute_logp=SimpleNamespace(remote=_compute_logp))
    with pytest.raises(_LoopDied if dies else _StopLoop):
        megatron_server.run_megatron_dp_models_loop_worker._function(0, 1, handle, [actor])


def test_retried_loop_answers_each_request_with_its_own_log_probs(monkeypatch):
    """Verify a retried loop delivers each request's own log-probs and fails orphaned in-flight requests."""
    manager = _manager()
    lost = manager.submit([1, 2, 3])
    later = manager.submit([4, 5, 6])

    # Attempt 1 takes the first request, then its process dies before the result is collected.
    _run_loop_attempt(monkeypatch, _ManagerHandle(manager, stop_after_saves=1), dies=True)
    loads_while_orphaned = manager.get_loads()
    assert loads_while_orphaned["running_by_worker"] == {"rank_0": 1}
    assert loads_while_orphaned["running_tokens"] == 2

    # Ray retries the task with the same arguments; attempt 2 computes the next request.
    _run_loop_attempt(monkeypatch, _ManagerHandle(manager, stop_after_saves=1), dies=False)

    assert manager.get_result(later)["log_probs"] == [5.0, 6.0]
    with pytest.raises(RuntimeError, match="restarted"):
        manager.get_result(lost)
    assert manager.get_stats() == {"queue_size": 0, "inflight_size": 0}
    assert manager.get_loads()["running_tokens"] == 0


def test_calls_from_a_replaced_loop_attempt_are_ignored(monkeypatch):
    """Verify stale get_input_data and save_log_probs calls from a dead attempt do not disturb the active attempt."""
    monkeypatch.setattr(megatron_server.ray, "put", lambda value: value)
    manager = _manager()
    first = manager.submit([1, 2, 3])
    second = manager.submit([4, 5, 6])
    manager.submit([7, 8, 9])
    manager.start_worker("rank_0", "dead")
    stale_batch, _ = manager.get_input_data("rank_0", "dead")
    manager.start_worker("rank_0", "retry")

    batch, _ = manager.get_input_data("rank_0", "retry")

    # Calls that the dead attempt sent before it died may still run on the manager, after the retry took a batch.
    assert manager.get_input_data("rank_0", "dead") is None
    assert manager.get_stats()["queue_size"] == 1
    assert manager.save_log_probs("rank_0", stale_batch, [{"log_probs": [2.0, 3.0]}]) == []

    manager.save_log_probs("rank_0", batch, [{"log_probs": [5.0, 6.0]}])
    assert manager.get_result(second)["log_probs"] == [5.0, 6.0]
    with pytest.raises(RuntimeError, match="restarted"):
        manager.get_result(first)


def test_canceled_lost_request_clears_failure_state(monkeypatch):
    """Verify canceling an orphaned request before or after worker restart drops any stored restart error."""
    monkeypatch.setattr(megatron_server.ray, "put", lambda value: value)
    manager = _manager()
    canceled_before = manager.submit([1, 2, 3])
    canceled_after = manager.submit([4, 5, 6])
    manager.start_worker("rank_0", "dead")
    manager.get_input_data("rank_0", "dead")
    manager.get_input_data("rank_0", "dead")

    manager.cancel_request(canceled_before)
    manager.start_worker("rank_0", "retry")
    manager.cancel_request(canceled_after)

    assert manager.get_result(canceled_before) is None
    assert manager.get_result(canceled_after) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
