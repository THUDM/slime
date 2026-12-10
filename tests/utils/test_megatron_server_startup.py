from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from slime.backends.megatron_utils.server import megatron_server
from slime.ray import actor_group

NUM_GPUS = 0


def _sample_manager(args):
    return megatron_server.SampleManager.__ray_metadata__.modified_class(args, None)


class _ActorHandleShim:
    """Expose SampleManager methods through `.remote(...)` like a Ray ActorHandle."""

    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        return SimpleNamespace(remote=getattr(self._target, name))


def test_register_training_actors_defaults_start_version_to_zero():
    manager = _sample_manager(Namespace())

    configuration = manager.register_training_actors("actor", [], Namespace())

    assert configuration == {"update_weight_start_version": 0}


def test_register_training_actors_uses_configured_start_version():
    manager = _sample_manager(Namespace(update_weight_start_version=7))

    configuration = manager.register_training_actors("actor", [], Namespace())

    assert configuration == {"update_weight_start_version": 7}


@pytest.mark.parametrize(
    ("manager_start_version", "group_start_version", "expected_version"),
    [
        (None, None, 0),
        (5, 5, 5),
        (9, 2, 9),
    ],
)
def test_ray_train_group_create_registers_with_sample_manager(
    monkeypatch, manager_start_version, group_start_version, expected_version
):
    """Verify RayTrainGroup.create registers actors against SampleManager and propagates start version."""
    manager_args = Namespace()
    if manager_start_version is not None:
        manager_args.update_weight_start_version = manager_start_version
    manager_handle = _ActorHandleShim(_sample_manager(manager_args))

    group_args = Namespace(train_env_vars={}, offload_train=False, use_routing_replay=False)
    if group_start_version is not None:
        group_args.update_weight_start_version = group_start_version

    worker = Mock()
    worker.get_master_addr_and_port.remote.return_value = ("127.0.0.1", 12345)
    worker.init.remote.return_value = 0
    remote_class = Mock()
    remote_class.options.return_value = remote_class
    remote_class.remote.return_value = worker

    monkeypatch.setattr(actor_group.ray, "remote", lambda **kw: lambda cls: remote_class)
    monkeypatch.setattr(actor_group.ray, "get", lambda value: value)

    group = actor_group.RayTrainGroup(
        group_args,
        num_nodes=1,
        num_gpus_per_node=1,
        pg=(object(), [0], [0]),
        role="actor",
        actor_cls=object,
    )

    assert group.create(rollout_manager=manager_handle) == [0]
    init_args = worker.init.remote.call_args.args[0]
    assert init_args.update_weight_start_version == expected_version
    assert group._disk_weight_version == expected_version
    worker.set_rollout_manager.remote.assert_called_once_with(manager_handle)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
