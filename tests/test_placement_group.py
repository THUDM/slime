import sys
from argparse import Namespace
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock, call

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slime.ray import placement_group
from slime.ray.placement_group import _create_placement_group, _get_placement_group_layout

NUM_GPUS = 0


def _args(**overrides):
    values = {
        "actor_num_nodes": 2,
        "actor_num_gpus_per_node": 8,
        "rollout_num_gpus": 32,
        "debug_train_only": False,
        "debug_rollout_only": False,
        "colocate": False,
        "rollout_external": False,
    }
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, (48, 16), id="normal_non_colocate"),
        pytest.param({"debug_train_only": True}, (16, 0), id="debug_train_only"),
        pytest.param({"debug_rollout_only": True}, (32, 0), id="debug_rollout_only"),
        pytest.param({"colocate": True, "rollout_num_gpus": 8}, (16, 0), id="colocate_rollout_less_than_actor"),
        pytest.param({"colocate": True, "rollout_num_gpus": 16}, (16, 0), id="colocate_rollout_equals_actor"),
        pytest.param({"colocate": True, "rollout_num_gpus": 32}, (32, 0), id="colocate_rollout_more_than_actor"),
        pytest.param({"rollout_num_gpus": 0}, (16, 16), id="zero_rollout_gpus"),
        pytest.param({"colocate": True, "rollout_num_gpus": 0}, (16, 0), id="colocate_zero_rollout_gpus"),
        pytest.param({"rollout_external": True}, (16, 16), id="external"),
        pytest.param({"rollout_external": True, "debug_rollout_only": True}, (16, 0), id="external_debug_rollout"),
    ],
)
def test_placement_group_layout(overrides, expected):
    assert _get_placement_group_layout(_args(**overrides)) == expected


@pytest.fixture
def discovery(monkeypatch):
    pg = Mock()
    actors = [Mock() for _ in range(3)]
    ray = Mock()
    ray.wait.return_value = ([pg.ready.return_value], [])
    info_actor = Mock()
    info_actor.options.return_value.remote.side_effect = actors
    remove = Mock()
    monkeypatch.setattr(placement_group, "placement_group", Mock(return_value=pg))
    monkeypatch.setattr(placement_group, "InfoActor", info_actor)
    monkeypatch.setattr(placement_group, "ray", ray)
    monkeypatch.setattr(import_module("ray.util.placement_group"), "remove_placement_group", remove)
    return pg, actors, ray, remove


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_gpu_discovery_failure_cleans_up_and_preserves_error(discovery, cleanup_fails, caplog):
    pg, actors, ray, remove = discovery
    error = RuntimeError("GPU discovery failed")
    ray.get.side_effect = error
    if cleanup_fails:
        ray.kill.side_effect = [RuntimeError("kill failed"), None, None]
        remove.side_effect = RuntimeError("remove failed")

    with pytest.raises(RuntimeError) as exc:
        _create_placement_group(3)

    assert exc.value is error
    ray.get.assert_called_once_with([actor.get_ip_and_gpu_id.remote.return_value for actor in actors])
    assert ray.kill.call_args_list == [call(actor) for actor in actors]
    remove.assert_called_once_with(pg)
    if cleanup_fails:
        assert "kill failed" in caplog.text
        assert "remove failed" in caplog.text


def test_partial_info_actor_creation_failure_releases_created_actor(discovery):
    pg, actors, ray, remove = discovery
    error = RuntimeError("could not create second actor")
    placement_group.InfoActor.options.return_value.remote.side_effect = [actors[0], error]

    with pytest.raises(RuntimeError) as exc:
        _create_placement_group(3)

    assert exc.value is error
    ray.get.assert_not_called()
    ray.kill.assert_called_once_with(actors[0])
    remove.assert_called_once_with(pg)


@pytest.mark.parametrize("error", [RuntimeError("wait failed"), KeyboardInterrupt()])
def test_placement_group_wait_failure_releases_group(discovery, error):
    pg, _, ray, remove = discovery
    ray.wait.side_effect = error

    with pytest.raises(type(error)) as exc:
        _create_placement_group(3)

    assert exc.value is error
    placement_group.InfoActor.options.assert_not_called()
    ray.kill.assert_not_called()
    remove.assert_called_once_with(pg)


def test_info_actor_kill_failure_still_kills_remaining_actors_and_releases_group(discovery):
    pg, actors, ray, remove = discovery
    ray.get.return_value = [("10.0.0.1", i) for i in range(3)]
    error = RuntimeError("kill failed")
    ray.kill.side_effect = [error, None, None]

    with pytest.raises(RuntimeError) as exc:
        _create_placement_group(3)

    assert exc.value is error
    assert ray.kill.call_args_list == [call(actor) for actor in actors]
    remove.assert_called_once_with(pg)


def test_invalid_gpu_id_releases_group_after_discovery(discovery):
    pg, actors, ray, remove = discovery
    ray.get.return_value = [("10.0.0.1", "invalid")] * 3

    with pytest.raises(ValueError, match="invalid"):
        _create_placement_group(3)

    assert ray.kill.call_args_list == [call(actor) for actor in actors]
    remove.assert_called_once_with(pg)


def test_gpu_discovery_returns_sorted_placement_and_kills_only_actors(discovery):
    pg, actors, ray, remove = discovery
    ray.get.return_value = [("10.0.0.10", 1), ("10.0.0.2", 5), ("10.0.0.2", 3)]

    assert _create_placement_group(3) == (pg, [2, 1, 0], [3, 5, 1])
    assert ray.kill.call_args_list == [call(actor) for actor in actors]
    remove.assert_not_called()


def test_create_zero_gpu_placement_group_is_empty(discovery):
    _, _, ray, remove = discovery
    assert _create_placement_group(0) == (None, [], [])
    placement_group.placement_group.assert_not_called()
    placement_group.InfoActor.options.assert_not_called()
    ray.kill.assert_not_called()
    remove.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
