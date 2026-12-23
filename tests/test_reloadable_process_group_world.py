from __future__ import annotations

import ast
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from slime.utils import distributed_utils
from slime.utils import reloadable_process_group as rpg

NUM_GPUS = 0


def _run_pp_group_reload_worker(rank: int, world_size: int, rendezvous_path: str) -> None:
    timeout = timedelta(seconds=30)
    rpg.monkey_patch_torch_dist()
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_path}",
        rank=rank,
        world_size=world_size,
        timeout=timeout,
    )
    distributed_utils.init_gloo_group()
    rpg.register_default_process_group(timeout=timeout)

    # Exercise the accelerator lifecycle with Gloo so this remains a CPU test.
    # The contract under test is WORLD/subgroup teardown ordering, not a vendor
    # communication backend.
    rpg._uses_accelerator_backend = lambda _backend: True

    group_specs = [
        ([0], "TP_0"),
        ([1], "TP_1"),
        ([2], "TP_2"),
        ([3], "TP_3"),
        ([0, 1, 2, 3], "PP"),
        ([0, 3], "EMBEDDING"),
        ([0], "POSITION_EMBEDDING"),
        ([0, 2], "DP_0"),
        ([1, 3], "DP_1"),
    ]
    groups = [
        dist.new_group(ranks=ranks, backend="gloo", timeout=timeout, group_desc=desc) for ranks, desc in group_specs
    ]
    pp_group = groups[4]

    # Retaining the groups must preserve both the underlying handles and the memory guard.
    resident = rpg.ProcessGroupOffload(enabled=False)
    world = dist.group.WORLD
    handles = [group.group for group in groups]
    with pytest.MonkeyPatch.context() as patch:
        cleared = []
        patch.setattr(rpg, "available_memory", lambda: {"free_GB": 1})
        patch.setattr(rpg, "clear_memory", lambda: cleared.append(True))
        for _ in range(2):
            resident.sleep()
            resident.wake_up()
            assert dist.group.WORLD is world
            assert all(group.group is handle for group, handle in zip(groups, handles, strict=True))
            value = torch.tensor(rank + 1)
            dist.all_reduce(value, group=pp_group)
            assert value.item() == sum(range(1, world_size + 1))
        assert cleared == [True, True]

    offload = rpg.ProcessGroupOffload(enabled=True)
    for generation in range(2):
        offload.sleep()
        assert all(group.group is None for group in groups)

        offload.wake_up()
        assert all(group.group is not None for group in groups)

        # Keep this NUM_GPUS=0 regression independent of CUDA-specific memory
        # checks while still exercising a real collective on the reloaded PP group.
        dist.barrier(group=pp_group)
        assert dist.get_world_size(pp_group) == world_size

        state = rpg.default_process_group_states[rpg.os.getpid()]
        assert state.generation == 2 * (generation + 1)

    dist.destroy_process_group()


def _run_backend_normalization_worker(_rank: int) -> None:
    calls = []
    mapped_backends = []

    def old_new_group(*args, **kwargs):
        calls.append((args, kwargs))
        return f"group-{len(calls)}"

    def process_group_backend(backend):
        mapped_backends.append(backend)
        return "mccl" if backend == "nccl" else backend

    rpg.old_new_group_dict.clear()
    rpg.default_process_group_states.clear()
    rpg.dist.new_group = old_new_group
    rpg.dist.get_backend = lambda: "gloo"
    rpg.accelerator.process_group_backend = process_group_backend
    rpg.monkey_patch_torch_dist()

    gloo_group = rpg.dist.new_group(ranks=[0], backend="gloo")
    assert gloo_group == "group-1"
    assert calls[-1][1]["backend"] == "gloo"
    assert mapped_backends == []

    mccl_group = rpg.dist.new_group([0], None, "nccl")
    assert mccl_group == "group-2"
    assert calls[-1][0][2] == "mccl"
    assert mapped_backends == ["nccl"]


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["nccl", "mccl", "cpu:gloo,musa:mccl"])
def test_accelerator_backend_detection(backend):
    assert rpg._uses_accelerator_backend(backend)


@pytest.mark.unit
def test_new_group_normalizes_only_logical_nccl_backend():
    # monkey_patch_torch_dist replaces process-wide torch.distributed symbols,
    # so isolate this behavior check in a spawned process.
    mp.spawn(_run_backend_normalization_worker, nprocs=1, join=True)


@pytest.mark.unit
def test_register_default_process_group_captures_rendezvous_state(monkeypatch):
    timeout = timedelta(minutes=7)
    monkeypatch.setattr(rpg, "default_process_group_states", {})
    monkeypatch.setattr(rpg.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(rpg.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(rpg.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(rpg.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(rpg, "_get_default_store", lambda: "rendezvous-store")

    rpg.register_default_process_group(timeout=timeout)

    state = rpg.default_process_group_states[rpg.os.getpid()]
    assert state.backend == "nccl"
    assert state.timeout == timeout
    assert state.store == "rendezvous-store"
    assert state.rank == 3
    assert state.world_size == 8
    assert not state.accelerator_world_destroyed


@pytest.mark.unit
def test_world_and_subgroups_follow_destroy_reload_order(monkeypatch):
    timeout = timedelta(minutes=2)
    state = rpg._DefaultProcessGroupState(
        backend="nccl",
        timeout=timeout,
        store="base-store",
        rank=1,
        world_size=4,
    )
    monkeypatch.setattr(rpg, "default_process_group_states", {rpg.os.getpid(): state})

    events = []

    def barrier(group=None):
        events.append(("barrier", "WORLD" if group is None else group))

    def init_process_group(**kwargs):
        events.append(("init", kwargs))

    monkeypatch.setattr(rpg.dist, "barrier", barrier)
    monkeypatch.setattr(rpg.dist, "destroy_process_group", lambda: events.append(("destroy_world",)))
    monkeypatch.setattr(rpg.dist, "init_process_group", init_process_group)
    monkeypatch.setattr(rpg, "PrefixStore", lambda prefix, store: (prefix, store))
    monkeypatch.setattr(rpg, "get_gloo_group", lambda: "canonical-gloo")
    monkeypatch.setattr(rpg, "set_gloo_group", lambda group: events.append(("set_gloo", group)))
    monkeypatch.setattr(rpg, "_get_default_group", lambda: "cpu-world")
    monkeypatch.setattr(rpg, "init_gloo_group", lambda: events.append(("init_canonical_gloo",)))
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "invalidate_process_groups",
        staticmethod(lambda: events.append(("invalidate_subgroups",))),
    )
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "reload_process_groups",
        staticmethod(lambda: events.append(("reload_subgroups",))),
    )

    rpg.destroy_process_groups()

    assert state.accelerator_world_destroyed
    assert state.generation == 1
    assert events == [
        ("barrier", "canonical-gloo"),
        ("destroy_world",),
        ("invalidate_subgroups",),
        ("set_gloo", None),
        (
            "init",
            {
                "backend": "gloo",
                "store": ("slime-reloadable-world-1-gloo", "base-store"),
                "rank": 1,
                "world_size": 4,
                "timeout": timeout,
            },
        ),
        ("set_gloo", "cpu-world"),
    ]

    events.clear()
    rpg.reload_process_groups()

    assert not state.accelerator_world_destroyed
    assert state.generation == 2
    assert events == [
        ("barrier", "WORLD"),
        ("destroy_world",),
        ("set_gloo", None),
        (
            "init",
            {
                "backend": "nccl",
                "store": ("slime-reloadable-world-2-nccl", "base-store"),
                "rank": 1,
                "world_size": 4,
                "timeout": timeout,
            },
        ),
        ("init_canonical_gloo",),
        ("reload_subgroups",),
    ]


@pytest.mark.unit
def test_invalidating_wrappers_drops_every_stale_group_handle(monkeypatch):
    groups = [SimpleNamespace(group=object()), SimpleNamespace(group=object())]
    monkeypatch.setattr(rpg.ReloadableProcessGroup, "GROUPS", {rpg.os.getpid(): groups})

    rpg.ReloadableProcessGroup.invalidate_process_groups()

    assert all(group.group is None for group in groups)


@pytest.mark.unit
def test_pp_topology_survives_repeated_world_and_subgroup_reload(tmp_path):
    world_size = 4
    mp.spawn(
        _run_pp_group_reload_worker,
        args=(world_size, str(tmp_path / "rendezvous")),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.unit
def test_unregistered_world_preserves_subgroup_only_behavior(monkeypatch):
    events = []
    monkeypatch.setattr(rpg, "default_process_group_states", {})
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "destroy_process_groups",
        staticmethod(lambda: events.append("destroy_subgroups")),
    )
    monkeypatch.setattr(
        rpg.ReloadableProcessGroup,
        "reload_process_groups",
        staticmethod(lambda: events.append("reload_subgroups")),
    )
    monkeypatch.setattr(
        rpg.dist,
        "destroy_process_group",
        lambda: pytest.fail("unregistered WORLD must not be destroyed"),
    )

    rpg.destroy_process_groups()
    rpg.reload_process_groups()

    assert events == ["destroy_subgroups", "reload_subgroups"]


@pytest.mark.unit
@pytest.mark.parametrize("offload_groups", [False, True])
@pytest.mark.parametrize("pp_size", [1, 2, 4])
@pytest.mark.parametrize("use_critic", [False, True])
def test_offload_group_lifecycle_keeps_tensor_offload_and_weight_sync(
    monkeypatch, offload_groups, pp_size, use_critic
):
    # Run the actor methods without importing the GPU-only Megatron and memory saver stack.
    source = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/actor.py"
    actor = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "MegatronTrainRayActor"
    )
    methods = [
        node
        for node in actor.body
        if isinstance(node, ast.FunctionDef) and node.name in {"sleep", "wake_up", "update_weights"}
    ]
    events = []
    monkeypatch.setattr(rpg, "destroy_process_groups", lambda: events.append("destroy"))
    monkeypatch.setattr(rpg, "reload_process_groups", lambda: events.append("reload"))
    env = dict(
        timer=lambda fn: fn,
        print_memory=lambda *args: None,
        clear_memory=lambda **kwargs: None,
        reset_cuda_stack_size=lambda: None,
        mpu=SimpleNamespace(get_pipeline_model_parallel_world_size=lambda: pp_size),
        accelerator=SimpleNamespace(current_device=lambda: 0),
        get_gloo_group=lambda: "gloo",
        dist=SimpleNamespace(
            get_rank=lambda: 1,
            barrier=lambda **kw: events.append("connected" if kw.get("group") == "gloo" else "prime"),
        ),
        ray=SimpleNamespace(get=lambda ref: ref),
        torch_memory_saver=SimpleNamespace(
            pause=lambda: events.append("pause"), resume=lambda: events.append("resume"), disable=nullcontext
        ),
    )
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), env)
    args = SimpleNamespace(
        offload_train=True,
        offload_train_process_groups=offload_groups,
        use_critic=use_critic,
        colocate=False,
        debug_train_only=False,
        debug_rollout_only=False,
        rollout_external=True,
        use_fault_tolerance=False,
    )
    engines = SimpleNamespace(remote=lambda: ([object()], None, 0, None, None, None))
    trainer = SimpleNamespace(
        role="actor",
        args=args,
        _process_groups=rpg.ProcessGroupOffload(enabled=offload_groups),
        _switch_model=lambda tag: None,
        rollout_manager=SimpleNamespace(get_updatable_engines_and_lock=engines),
        weight_updater=SimpleNamespace(
            update_weights=lambda: events.append("sync"),
            connect_rollout_engines=lambda *a, **kw: events.append("connect"),
            disconnect_rollout_engines=lambda: events.append("disconnect"),
        ),
    )

    trainer.sleep = lambda: env["sleep"](trainer)
    trainer.wake_up = lambda: env["wake_up"](trainer)
    trainer.sleep()
    env["update_weights"](trainer)
    trainer.wake_up()

    destroy = ["destroy"] if offload_groups else []
    reload = ["reload"] if offload_groups else []
    sleep = (["disconnect"] if use_critic else []) + destroy + ["pause"]
    wake = ["resume"] + reload + (["prime"] if pp_size > 2 else [])
    if use_critic:
        assert events == sleep + wake + ["connect", "connected", "sync"] + sleep + wake
    else:
        assert events == sleep + reload + ["sync"] + destroy + wake


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
