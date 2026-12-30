import importlib
import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest

NUM_GPUS = 0


def _load_train_module(monkeypatch):
    if "sglang" not in sys.modules and importlib.util.find_spec("sglang") is None:
        sglang_args = types.ModuleType("slime.backends.sglang_utils.arguments")
        sglang_args.sglang_parse_args = lambda *a, **kw: None
        sglang_args.validate_args = lambda args: args
        monkeypatch.setitem(sys.modules, "slime.backends.sglang_utils.arguments", sglang_args)

    if "train" in sys.modules:
        return importlib.reload(sys.modules["train"])
    return importlib.import_module("train")


class _RemoteRecorder:
    def __init__(self, events, name, return_value=None):
        self._events = events
        self._name = name
        self._return_value = return_value

    def remote(self, *args, **kwargs):
        self._events.append(self._name)
        return self._return_value


class _FakeRolloutManager:
    def __init__(self, events):
        self.onload_weights = _RemoteRecorder(events, "onload_weights")
        self.training_ready = _RemoteRecorder(events, "training_ready")
        self.check_weights = _RemoteRecorder(events, "check_weights")
        self.onload_kv = _RemoteRecorder(events, "onload_kv")
        self.eval = _RemoteRecorder(events, "eval")
        self.generate = _RemoteRecorder(events, "generate", return_value="rollout-data")
        self.offload = _RemoteRecorder(events, "offload")
        self.training_completed = _RemoteRecorder(events, "training_completed")
        self.pause_rollout_admission = _RemoteRecorder(events, "pause_rollout_admission", return_value=False)
        self.resume_rollout_admission = _RemoteRecorder(events, "resume_rollout_admission")


class _FakeActorModel:
    def __init__(self, events):
        self._events = events

    def update_weights(self):
        self._events.append("update_weights")

    def async_train(self, rollout_id, rollout_data_ref, external_data=None):
        self._events.append("async_train")
        return "train-ref"

    def clear_memory(self):
        self._events.append("clear_memory")


def _run_train(monkeypatch, *, transport: str):
    train_module = _load_train_module(monkeypatch)
    events = []
    monkeypatch.setattr(train_module.ray, "get", lambda ref: ref)
    monkeypatch.setattr(
        train_module,
        "create_training_models",
        lambda args, pgs, rm: (_FakeActorModel(events), None),
    )

    args = SimpleNamespace(
        release_train=False,
        offload_rollout=True,
        offload_train=True,
        use_critic=False,
        num_critic_only_steps=0,
        check_weight_update_equal=False,
        num_rollout=1,
        start_rollout_id=0,
        eval_interval=None,
        skip_eval_before_train=True,
        save_interval=None,
        update_weight_mode="full",
        update_weight_transport=transport,
    )
    train_module.train(
        args, pgs={}, rollout_manager=_FakeRolloutManager(events), num_rollout_per_epoch=1, restore_plan=None
    )
    return events


@pytest.mark.unit
def test_train_skips_eager_onload_weights_for_full_disk_weight_update(monkeypatch):
    disk_events = _run_train(monkeypatch, transport="disk")
    assert "onload_weights" not in disk_events
    assert disk_events.count("update_weights") == 2

    nccl_events = _run_train(monkeypatch, transport="nccl")
    assert nccl_events.count("onload_weights") == 2
    assert nccl_events.count("update_weights") == 2
