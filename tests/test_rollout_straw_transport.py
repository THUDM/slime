import os
import pickle
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from straw.errors import IndeterminateCommit, StorageUnavailable

from slime.data.queue_data_source import RolloutQueueController
from slime.data.transport import (
    DiskPayloadRef,
    RolloutGroupRef,
    load_rollout_samples,
    pack_rollout_group,
    pack_rollout_payload,
    resolve_rollout_data_dir,
    rollout_store,
    seal_rollout_store,
    unpack_rollout_payload,
)
from slime.utils.types import Sample

NUM_GPUS = 0


@pytest.mark.parametrize("missing_engine", [False, True])
@pytest.mark.parametrize("previous_rollout", [-1, 7])
def test_weight_update_preserves_connections_or_recovers_missing_engine(monkeypatch, missing_engine, previous_rollout):
    from slime.ray import rollout
    from slime.ray.serving import ServingCluster

    manager = object.__new__(rollout.RolloutManager.__ray_metadata__.modified_class)
    manager.rollout_id = previous_rollout
    manager.servers = {}
    calls = []

    def recover():
        calls.append("recover")
        server.num_new_engines = 1

    # A fresh or reattached trainer needs these pending connection markers even
    # when a retained manager still has the old driver's rollout ID.
    server = SimpleNamespace(
        update_weights=True,
        all_engines=[None if missing_engine else object(), object()],
        num_new_engines=2,
        recover=recover,
    )
    serving = object.__new__(ServingCluster.__ray_metadata__.modified_class)
    serving.servers = {"model": server}
    serving._health_monitors = []
    manager.serving = SimpleNamespace(
        recover_updatable_engines=SimpleNamespace(remote=serving.recover_updatable_engines)
    )
    monkeypatch.setattr(rollout.ray, "get", lambda value: value)
    manager.recover_updatable_engines()
    assert calls == (["recover"] if missing_engine else [])
    assert manager.servers["model"].num_new_engines == (1 if missing_engine else 2)


@pytest.mark.parametrize("evaluation", [False, True])
def test_rollout_boundary_checks_serving_before_returning_data(monkeypatch, evaluation):
    from slime.ray import rollout

    events = []
    manager = object.__new__(rollout.RolloutManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(
        ci_test=False, use_fault_tolerance=False, debug_train_only=False, save_debug_rollout_data=None
    )
    manager.batch_builder = SimpleNamespace()
    manager.data_source = object()
    manager.eval_generate_rollout = object()
    manager.health_monitoring_resume = lambda: events.append("resume")
    manager._generate = lambda *a: events.append("generate") or "batch"

    def finish():
        events.append("check")
        return {"live": object()}

    manager.serving = SimpleNamespace(finish_rollout=SimpleNamespace(remote=finish))
    monkeypatch.setattr(rollout.ray, "get", lambda value: value)
    monkeypatch.setattr(
        rollout,
        "call_rollout_fn",
        lambda *a, **kw: events.append("generate") or SimpleNamespace(data=[], metrics=None),
    )
    monkeypatch.setattr(rollout, "save_debug_rollout_data", lambda *a, **kw: None)
    monkeypatch.setattr(rollout, "log_eval_rollout_data", lambda *a, **kw: None)
    if evaluation:
        manager.eval(0)
    else:
        assert manager.generate(0) == "batch"
    assert events == ["resume", "generate", "check"]
    assert set(manager.servers) == {"live"}


def test_cpu_rollout_imports_do_not_require_sglang():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

class NoSGLang(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'sglang', 'sglang_router'}:
            raise ModuleNotFoundError(f'CPU rollout imported {fullname}', name=fullname)

sys.meta_path.insert(0, NoSGLang())
from slime.ray.rollout import RolloutManager
from slime.rollout.sglang_rollout import generate_and_rm
from slime.rollout.fully_async_distributed import RolloutScheduler
assert not any(name.split('.')[0] in {'sglang', 'sglang_router'} for name in sys.modules)
""",
        ],
        check=True,
        timeout=60,
    )


@pytest.fixture
def args(tmp_path):
    return SimpleNamespace(
        rollout_data_transport="straw", rollout_data_dir=str(tmp_path), rollout_sample_filter_path=None, save=None
    )


@pytest.mark.parametrize("queue_source", [False, True])
@pytest.mark.parametrize("serving_owned", [False, True])
def test_custom_source_constructor_keeps_args_only_contract(args, monkeypatch, queue_source, serving_owned):
    from slime.data import queue_data_source, transport
    from slime.data.checkpoint import RestorePlan
    from slime.ray import rollout

    calls = []
    handle = SimpleNamespace(close=SimpleNamespace(remote=lambda: calls.append("controller_close")))

    class CustomSource(queue_data_source.QueueReader if queue_source else object):
        def __init__(self, config):
            assert config is args
            calls.append("source_init")
            if queue_source:
                self.controller = handle

        def close(self):
            calls.append("source_close")

    def create_controller(config, *, restore_plan):
        assert config is args and restore_plan is plan
        calls.append("controller_init")
        return handle

    plan = RestorePlan()
    args.debug_train_only = True
    # Train-only parsing omits SGLang options even when GPU counts remain set
    # and the serving owner supplies an empty deployment snapshot.
    args.rollout_num_gpus = 8
    args.rollout_num_gpus_per_engine = 1
    args.data_source_path = "user.CustomSource"
    args.rollout_function_path = args.eval_function_path = "user.rollout"
    args.custom_reward_post_process_path = args.custom_convert_samples_to_train_data_path = None
    original = vars(args).copy()
    monkeypatch.setattr(rollout, "check_rollout_storage", lambda _: None)
    monkeypatch.setattr(rollout, "init_http_client", lambda _: pytest.fail("Train-only replay initialized HTTP"))
    monkeypatch.setattr(queue_data_source, "create_queue_controller", create_controller)
    monkeypatch.setattr(rollout, "load_function", lambda path: CustomSource if path == args.data_source_path else None)
    monkeypatch.setattr(rollout, "init_tracking", lambda *a, **kw: None)
    monkeypatch.setattr(rollout.logging_utils, "finish_tracking", lambda _: None)
    monkeypatch.setattr(rollout, "Lock", SimpleNamespace(options=lambda **kw: SimpleNamespace(remote=lambda: None)))
    monkeypatch.setattr(rollout.ray, "get", lambda value, **kw: value)
    monkeypatch.setattr(rollout.ray, "kill", lambda *a, **kw: None)
    monkeypatch.setattr(transport, "seal_rollout_store", lambda _: None)
    serving, deployment = None, None
    if serving_owned:
        from slime.ray.serving import ServingDeployment

        serving = SimpleNamespace(
            get_queue_controller=SimpleNamespace(remote=lambda: create_controller(args, restore_plan=plan)),
            dispose=SimpleNamespace(remote=lambda: None if queue_source else calls.append("controller_close")),
        )
        deployment = ServingDeployment(
            placements={"rollout": None}, servers={}, controller=None, restore_plan=plan, routers={}, engine_lock=None
        )
    manager = rollout.RolloutManager.__ray_metadata__.modified_class(
        args, None, restore_plan=plan, serving=serving, deployment=deployment
    )
    assert manager.servers == {}
    assert manager.controller is manager.batch_builder.controller is handle
    assert vars(args) == original
    manager.dispose()
    expected = ["source_init"]
    if not queue_source:
        expected.append("controller_init")
    expected.append("source_close")
    if not queue_source and not serving_owned:
        expected.append("controller_close")
    assert calls == expected


def test_directory_requires_explicit_shared_root_or_checkpoint(tmp_path):
    args = SimpleNamespace(rollout_data_dir=None, save=None)
    with pytest.raises(ValueError, match="--rollout-data-dir or --save"):
        resolve_rollout_data_dir(args)
    args.save = str(tmp_path)
    resolve_rollout_data_dir(args)
    assert args.rollout_data_dir == str(tmp_path / "rollout_data")
    args.rollout_data_dir = str(tmp_path / "explicit")
    resolve_rollout_data_dir(args)
    assert args.rollout_data_dir == str(tmp_path / "explicit")


@pytest.mark.parametrize(
    "options",
    [
        "",
        "--save-debug-rollout-data x.pt",
        "--rollout-data-transport straw",
        "--save=/shared/ckpt",
        "--rollout-data-dir /shared/data",
    ],
)
def test_local_test_launcher_does_not_invent_storage_paths(options, monkeypatch):
    from slime.utils.external_utils import command_utils

    commands = []
    monkeypatch.setattr(command_utils, "exec_command", commands.append)
    monkeypatch.setattr(command_utils, "check_has_nvlink", lambda: False)
    monkeypatch.setattr(command_utils.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
    monkeypatch.setenv("SLIME_SCRIPT_EXTERNAL_RAY", "0")
    monkeypatch.setenv("SLIME_SCRIPT_ENABLE_RAY_SUBMIT", "1")
    command_utils.execute_train(options, num_gpus_per_node=1, megatron_model_type=None)
    assert commands[-1].count("--rollout-data-dir") == options.count("--rollout-data-dir")
    assert options in commands[-1]


@pytest.mark.parametrize("segment_mib", [None, 1])
def test_packs_are_readable_before_full_and_respect_size_override(args, segment_mib):
    args.rollout_queue_segment_mib = segment_mib
    store, _, _ = rollout_store(args)
    assert store.segment_target_bytes == (1024**3 if segment_mib is None else 1024**2)
    references = []
    for index in range(4):
        reference = pack_rollout_payload([Sample(index=index, response="x" * 400_000)], args, 0)
        assert reference.load()[0].response == "x" * 400_000
        references.append(reference)
    packs = list(Path(args.rollout_data_dir).rglob("*.pack"))
    assert len(packs) == 1 if segment_mib is None else len(packs) > 1
    # Rotation must preserve every earlier publication, without sealing the writer.
    assert [reference.load()[0].index for reference in references] == list(range(4))


def test_payload_reference_is_small_and_readable_by_independent_process(args, tmp_path):
    tensor = torch.arange(1_000_000, dtype=torch.int32)
    sample = Sample(tokens=[1, 2], response_length=1, rollout_routed_experts=tensor)
    packed = pack_rollout_payload(dict(sample=sample, tensor=tensor, alias=tensor, text="x" * 1_000_000), args, 0)
    assert isinstance(packed, DiskPayloadRef)
    assert len(pickle.dumps(packed)) < 1024
    path = tmp_path / "reference.pkl"
    path.write_bytes(pickle.dumps(packed))
    # Reading while the writer is open must work, with no format environment variable.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle, sys
from slime.data.tensor import TensorRef
value = pickle.load(open(sys.argv[1], 'rb')).load()
assert value['tensor'] is value['alias']
assert value['tensor'][-1].item() == 999999
assert len(value['text']) == 1_000_000
assert isinstance(value['sample'].rollout_routed_experts, TensorRef)
assert value['sample'].rollout_routed_experts[999990:].tolist() == list(range(999990, 1000000))
""",
            str(path),
        ],
        check=True,
        timeout=60,
        env=dict(os.environ),
    )


def test_batch_manifest_reuses_sorted_group_refs_without_reading_samples(args, monkeypatch):
    from slime.rollout.base_types import finalize_rollout_groups

    groups = [pack_rollout_group([[Sample(index=i, rollout_id=i, response="x" * 1_000_000)]], args, 0) for i in (2, 1)]

    def unexpected_read(ref):
        raise AssertionError("batch assembly must not load sample payloads")

    with monkeypatch.context() as m:
        m.setattr(DiskPayloadRef, "load", unexpected_read)
        result = finalize_rollout_groups(args, 0, groups)
        assert pack_rollout_payload(result.samples, args, 0) is result.samples
    assert isinstance(result.samples, DiskPayloadRef)
    assert result.samples.manifest.manifest.segment.size < 8192
    stored = result.samples.load()
    assert all(isinstance(ref, RolloutGroupRef) for ref in stored)
    assert [ref.index for ref in stored] == [1, 2]
    assert stored == groups
    restored = load_rollout_samples(result.samples)
    assert [group[0][0].index for group in restored] == [1, 2]
    assert len(restored[0][0][0].response) == 1_000_000


def test_batch_hook_changes_are_saved_once_after_loading_groups(args, monkeypatch):
    from slime.rollout.base_types import finalize_rollout_groups
    from slime.utils import misc

    groups = [pack_rollout_group([Sample(index=i, reward=i)], args, 0) for i in (2, 1)]
    calls = []

    def filter_batch(received_args, samples):
        assert received_args is args
        calls.append([group[0].index for group in samples])
        samples.pop()
        samples[0][0].reward = 42

    args.rollout_sample_filter_path = "test.batch_filter"
    monkeypatch.setattr(misc, "load_function", lambda path: filter_batch)
    result = finalize_rollout_groups(args, 0, groups)
    assert calls == [[1, 2]]
    restored = load_rollout_samples(result.samples)
    assert len(restored) == 1
    assert restored[0][0].reward == 42


def test_fully_async_stores_groups_while_collecting_the_batch(args, monkeypatch):
    import asyncio

    from slime.rollout import fully_async_rollout as fa

    args.rollout_batch_size = 2
    args.dynamic_sampling_filter_path = None
    saved = []

    def pack(group, *a, **kwargs):
        ref = pack_rollout_group(group, *a, **kwargs)
        saved.append(ref)
        return ref

    def take(limit):
        assert limit == 2 - len(saved)
        # Producing the next group requires the previous one to be on disk.
        if saved:
            assert saved[0].load()[0].index == 2
        return [(len(saved), [Sample(index=2 - len(saved), reward=1)])]

    worker = SimpleNamespace(queue_size=lambda: 0, get_completed_groups=take, resume=lambda: None, error=None)
    monkeypatch.setattr(fa, "_get_worker", lambda *a: worker)
    from slime.data import transport as rollout_transport

    monkeypatch.setattr(rollout_transport, "pack_rollout_group", pack)
    output = asyncio.run(fa._generate_rollout_async(args, 0, None))
    assert len(saved) == 2
    assert isinstance(output.samples, DiskPayloadRef)
    assert [group[0].index for group in load_rollout_samples(output.samples)] == [1, 2]


@pytest.mark.parametrize("all_samples_hook", [False, True])
@pytest.mark.parametrize("dynamic_filter", [False, True])
def test_synchronous_rollout_stores_during_generation_and_preserves_legacy_hook(
    args, monkeypatch, all_samples_hook, dynamic_filter
):
    import asyncio

    from slime.rollout import sglang_rollout as sr

    args.rollout_batch_size = 2
    args.n_samples_per_prompt = 1
    args.over_sampling_batch_size = 3 if dynamic_filter else 2
    args.dynamic_sampling_filter_path = "test.dynamic_filter" if dynamic_filter else None
    args.reward_key = None
    args.rollout_all_samples_process_path = "test.all_samples" if all_samples_hook else None
    saved = []
    hook_calls = []
    state = SimpleNamespace(remaining_batch_size=0, pendings=set(), reset=lambda: None)

    async def exercise():
        second = asyncio.Event()
        loop = asyncio.get_running_loop()

        async def generate(index):
            if index == 1 and not all_samples_hook:
                await second.wait()
                assert saved[0].load()[0].index == 2
            return [Sample(index=index, prompt="p", response="r", reward=index)]

        def submit(groups):
            state.remaining_batch_size += len(groups)
            state.pendings.update(
                asyncio.create_task(generate(index)) for index in ((2, 0, 1) if dynamic_filter else (2, 1))
            )

        def pack(group, *a, **kwargs):
            ref = pack_rollout_group(group, *a, **kwargs)
            saved.append(ref)
            loop.call_soon_threadsafe(second.set)
            return ref

        async def abort(*a):
            return []

        def hook(received_args, samples, source):
            hook_calls.append([group[0].index for group in samples])
            next(group[0] for group in samples if group[0].index == 1).reward = 42

        state.submit_generate_tasks = submit
        monkeypatch.setattr(sr, "GenerateState", lambda args: state)
        from slime.data import transport as rollout_transport

        monkeypatch.setattr(rollout_transport, "pack_rollout_group", pack)
        monkeypatch.setattr(sr, "abort", abort)
        monkeypatch.setattr(
            sr,
            "load_function",
            lambda path: (lambda args, group: group[0].reward > 0) if path == "test.dynamic_filter" else hook,
        )
        return await asyncio.wait_for(sr.generate_rollout_async(args, 0, lambda count: [None] * count), timeout=20)

    output, aborted = asyncio.run(exercise())
    assert isinstance(output.samples, DiskPayloadRef)
    assert aborted == []
    restored = load_rollout_samples(output.samples)
    assert [group[0].index for group in restored] == [1, 2]
    expected_hook_indices = [0, 1, 2] if dynamic_filter else [1, 2]
    assert hook_calls == ([expected_hook_indices] if all_samples_hook else [])
    assert restored[0][0].reward == (42 if all_samples_hook else 1)
    assert len(saved) == 2
    if dynamic_filter:
        assert output.metrics["rollout/raw_reward_before_filters"] == 1.0
    else:
        assert "rollout/raw_reward_before_filters" not in output.metrics


@pytest.mark.parametrize("form", ["raw", "wrapped", "stored", "accepted"])
def test_manager_adapts_legacy_samples_and_validates_accepted_refs(args, monkeypatch, form):
    from slime.data.queue_data_source import RolloutQueueController
    from slime.data.transport import RawRolloutRef, accept_raw_rollout
    from slime.ray import rollout
    from slime.rollout.base_types import RolloutFnTrainOutput, finalize_rollout_groups

    groups = [[Sample(index=1, tokens=[1, 2], response_length=1, reward=1)]]
    result = (
        finalize_rollout_groups(args, 0, [pack_rollout_group(groups[0], args, 0)])
        if form in {"stored", "accepted"}
        else RolloutFnTrainOutput(samples=groups, metrics={"custom": 1})
    )
    controller = RolloutQueueController(args)
    handle = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(controller, name))
            for name in ("begin_collection", "complete", "accepted")
        }
    )
    monkeypatch.setattr(rollout.ray, "get", lambda value: value)
    manager = object.__new__(rollout.RolloutManager.__ray_metadata__.modified_class)
    manager.serving = None
    manager.args = args
    manager.controller = handle
    args.load_debug_rollout_data = None
    manager.data_source = object()
    manager.batch_builder = SimpleNamespace()
    if form == "accepted":
        result = accept_raw_rollout(result, args, 0, controller=handle)
    manager.generate_rollout = lambda *a, **kw: groups[0] if form == "raw" else result
    previous_files = {path: path.read_bytes() for path in Path(args.rollout_data_dir).rglob("*.pack")}
    try:
        samples, metrics = manager._get_rollout_data(0)
        assert [sample.tokens for sample in samples] == [[1, 2]]
        ref = manager.batch_builder.raw_ref
        assert isinstance(ref, RawRolloutRef)
        assert controller.accepted(ref.receipt) == ref.receipt
        assert all(path.read_bytes()[: len(contents)] == contents for path, contents in previous_files.items())
        assert metrics == ({"custom": 1} if form == "wrapped" else None)
        if form == "accepted":
            assert ref is result
            assert len(previous_files) == len(list(Path(args.rollout_data_dir).rglob("*.pack")))
    finally:
        controller.close()


@pytest.mark.parametrize("transport", ["object-store", "nixl", "straw"])
def test_train_partitions_preserve_top_p_and_multimodal(args, monkeypatch, transport):
    from slime.data import batch_builder as rollout
    from slime.utils.data import process_rollout_data

    args.rollout_data_transport = transport
    if transport != "straw":
        args.rollout_data_dir = None
    manager = object.__new__(rollout.BatchBuilder)
    manager._plan = manager.batch_id = None
    manager.args = SimpleNamespace(**vars(args), global_batch_size=2)
    manager.rollout_id = 0
    manager.train_parallel_config = {"dp_size": 2}
    monkeypatch.setattr(rollout, "build_dp_schedule", lambda *a, **kw: ([[1], [0]], [[[0]], [[0]]], [1], [2]))
    sent = []

    def put(value, **kwargs):
        if transport == "straw":
            assert isinstance(value, DiskPayloadRef)
            assert len(pickle.dumps(value)) < 2048
        else:
            assert isinstance(value, dict)
            assert kwargs == ({"_tensor_transport": "nixl"} if transport == "nixl" else {})
        sent.append(value)
        return value

    monkeypatch.setattr(rollout.ray, "put", put)
    monkeypatch.setattr(rollout.ray, "get", lambda value: value)
    refs = manager.split_by_dp(
        dict(
            tokens=[[10, 11], [20, 21, 22]],
            rollout_ids=[0, 1],
            response_lengths=[1, 2],
            loss_masks=[[1], [0, 1]],
            rollout_top_p_token_ids=[[11], [21, 22]],
            rollout_top_p_token_offsets=[[0, 1], [0, 1, 2]],
            rollout_top_p_log_probs=[[-0.2], [-0.3, -0.4]],
            rollout_log_probs=[[-0.2], [-0.3, -0.4]],
            raw_reward=[1.0, 2.0],
            rewards=[-1.0, 1.0],
            multimodal_train_inputs=[None, {"pixel_values": torch.ones(3, 20, 20)}],
        )
    )
    assert len(sent) == 2
    batch = process_rollout_data(refs, 0, 2)
    assert batch["tokens"][0].tolist() == [20, 21, 22]
    assert batch["loss_masks"][0].tolist() == [0, 1]
    assert batch["total_lengths"] == [3]
    assert batch["local_raw_reward"] == [2.0]
    assert batch["rollout_top_p_token_offsets"][0].tolist() == [0, 1, 2]
    torch.testing.assert_close(batch["rollout_top_p_log_probs"][0], torch.tensor([-0.3, -0.4]))
    assert batch["multimodal_train_inputs"][0]["pixel_values"].shape == (3, 20, 20)


def test_durable_batch_replays_one_plan_and_rejects_mixed_ranks(args, monkeypatch):
    from dataclasses import replace

    from slime.data import batch_builder as module
    from slime.data.queue_data_source import RolloutQueueController
    from slime.data.transport import TrainBatchRef, accept_raw_rollout
    from slime.rollout.base_types import RolloutFnTrainOutput
    from slime.utils.data import process_rollout_data
    from slime.utils.misc import Box

    args.custom_reward_post_process_path = None
    args.custom_convert_samples_to_train_data_path = None
    args.global_batch_size = 2
    samples = [Sample(index=i, rollout_id=i, tokens=[1, 2], response_length=1) for i in range(2)]
    controller = RolloutQueueController(args)
    handle = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(controller, name))
            for name in (
                "begin_collection",
                "complete",
                "accepted",
                "batch",
                "plan_batch",
                "ready_batch",
                "training_state",
                "restore_training_state",
                "finish_batch",
            )
        }
    )
    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module.ray, "put", lambda value: value)
    monkeypatch.setattr(module, "build_dp_schedule", lambda *a, **kw: ([[0], [1]], [[[0]], [[0]]], [1], [2]))
    try:
        builder = module.BatchBuilder(args, controller=handle)
        builder.train_parallel_config = {"dp_size": 2}
        builder.raw_ref = accept_raw_rollout(RolloutFnTrainOutput(samples=samples), args, 0, controller=handle)
        assert builder.begin(samples) is None
        plan = controller.batch(builder.batch_id)
        assert not plan["ready"]
        assert "rng" not in builder._plan.load()
        # A crash before conversion commits reuses the selection without RNG state.
        assert builder.begin(samples) is None
        assert controller.batch(builder.batch_id) == plan
        refs = builder.split_by_dp({"tokens": [[1, 2], [1, 2]], "rollout_ids": [0, 1], "rewards": [0.0, 1.0]})
        assert controller.batch(builder.batch_id)["ready"]
        assert all(isinstance(box.inner, TrainBatchRef) for box in refs)
        assert len({box.inner.batch_id for box in refs}) == 1
        before = set(Path(args.rollout_data_dir).rglob("*.pack"))
        replay = builder.begin(samples)
        assert [box.inner for box in replay] == [box.inner for box in refs]
        assert before == set(Path(args.rollout_data_dir).rglob("*.pack"))
        assert process_rollout_data(refs, 0, 2)["tokens"][0].tolist() == [1, 2]
        mixed = [refs[0], Box(replace(refs[1].inner, batch_id="another-batch"))]
        with pytest.raises(ValueError, match="inconsistent batch identities"):
            process_rollout_data(mixed, 0, 2)
        args.save = str(Path(args.rollout_data_dir) / "checkpoint")
        builder.save(0)
        assert controller.queue._usage()["accepted_unprocessed"]["bytes"] > 0
        builder.training_completed(builder.rollout_id)
        assert controller.queue._usage()["accepted_unprocessed"]["bytes"] == 0
        assert not controller.queue.checkpoints  # runtime completion is not a checkpoint
        # Later production facts survive restoring the earlier training view.
        later = accept_raw_rollout(RolloutFnTrainOutput(samples=samples), args, 1, controller=handle)
        assert later.receipt.position == 2  # raw collection and accepted conversion precede it
        args.load = args.save
        builder.load(0)
        assert controller.queue._usage()["accepted_unprocessed"]["bytes"] > 0  # earlier consumer view is restored
        assert controller.training_state()["processed_cursor"] == 1
        assert controller.queue.read_commits().cursor == 3
        args.global_batch_size = 4
        with pytest.raises(ValueError, match="different selection or conversion plan"):
            builder.begin(samples)
    finally:
        controller.close()


def test_packed_tensors_handle_scalar_empty_and_bfloat16(args):
    original = {"scalar": torch.tensor(2.5), "empty": torch.empty(0, 3), "bf16": torch.ones(3, dtype=torch.bfloat16)}
    restored = unpack_rollout_payload(pack_rollout_payload(original, args, 0))
    for key in original:
        torch.testing.assert_close(restored[key], original[key])


def test_debug_dump_survives_removal_of_queue_storage(args, tmp_path):
    from straw.tensor import TensorRef

    from slime.observability.rollout_data_utils import load_debug_rollout_data, save_debug_rollout_data

    args.num_layers, args.num_experts, args.moe_router_topk = 1, 8, 2
    args.use_score_centering, args.score_centering_top_k, args.rollout_top_p = True, 2, 1.0
    args.use_rollout_routing_replay = True
    sample = Sample(
        index=0,
        tokens=[1, 2, 3],
        response_length=2,
        status=Sample.Status.COMPLETED,
        rollout_routed_experts=torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.uint8),
        rollout_topk_token_ids=[[1, 2], [3, 4]],
        rollout_topk_log_probs=[[-1.0, -2.0], [-1.0, -2.0]],
    )
    sample = pack_rollout_payload(sample, args, 0).load()
    refs = [sample.rollout_routed_experts, sample.rollout_topk_token_ids, sample.rollout_topk_log_probs]
    assert all(isinstance(ref, TensorRef) for ref in refs)
    assert len({ref.path for ref in refs}) == 1
    debug_path = str(tmp_path / "debug_{rollout_id}.pt")
    save_debug_rollout_data(debug_path, [sample], rollout_id=0, evaluation=False)
    seal_rollout_store(args)
    assert sample.rollout_topk_token_ids.load().tolist() == [[1, 2], [3, 4]]
    paths = {Path(ref.path) for ref in refs}
    assert len(paths) == 1
    for path in paths:
        path.unlink()
    [restored] = load_debug_rollout_data(debug_path, rollout_id=0)
    assert restored.tokens == sample.tokens
    assert isinstance(restored.rollout_routed_experts, torch.Tensor)
    assert restored.rollout_routed_experts.tolist() == [[[1, 2]], [[3, 4]]]
    assert restored.rollout_topk_token_ids.tolist() == [[1, 2], [3, 4]]
    assert not list(tmp_path.rglob("*.pack"))
    assert not list(tmp_path.glob("*.bin"))


def test_shared_storage_probe_reports_missing_mount(args, monkeypatch):
    from slime.data import transport as rollout_transport

    monkeypatch.setattr(rollout_transport.ray, "nodes", lambda: [])

    def fail(*a, **kw):
        raise FileNotFoundError("node cannot see shared file")

    monkeypatch.setattr(rollout_transport.ray, "get", fail)
    with pytest.raises(RuntimeError, match="All rollout/training nodes must share the run"):
        rollout_transport.check_rollout_storage(args)


def test_failed_flush_does_not_publish_a_reference(args, tmp_path, monkeypatch):
    from slime.data import transport as rollout_transport

    store, _, _ = rollout_transport.rollout_store(args)

    def fail(phase):
        if phase == "before_directory_sync":
            raise OSError("shared storage flush failed")

    with monkeypatch.context() as m:
        m.setattr(store.backend, "fault", fail)
        # Since straw 0.1.4, this persistent fault also blocks rollback's
        # directory sync, leaving cleanup pending with IndeterminateCommit.
        with pytest.raises((StorageUnavailable, IndeterminateCommit), match="shared storage flush failed"):
            pack_rollout_payload({"tensor": torch.arange(16)}, args, 0)
    # Once the fault clears, the same writer finishes cleanup and can publish.
    assert not list(tmp_path.rglob("*.pack"))
    restored = pack_rollout_payload({"tensor": torch.arange(16)}, args, 0).load()
    assert restored["tensor"].tolist() == list(range(16))


def test_straw_debug_archive_keys_lazy_tensors_gc_and_legacy_export(args, tmp_path):
    from slime.data.archive import RolloutArchive
    from slime.data.tensor import TensorRef
    from slime.data.transport import rollout_store
    from slime.observability.rollout_data_utils import load_debug_rollout_data, save_debug_rollout_data

    args.rollout_queue_online_gc = True
    tensor = torch.arange(8, dtype=torch.int32).reshape(2, 2, 2)
    sample = Sample(index=42, tokens=[1, 2, 3], response_length=2, reward=1.0, rollout_routed_experts=tensor)
    sample._queue_lease = {"task_id": "prompt:21", "queue_id": "parent"}
    sample._queue_source_positions = [999]
    original = pack_rollout_payload([sample], args, 0)
    [sample] = original.load()
    template = str(tmp_path / "archive_{rollout_id}.straw.json")
    save_debug_rollout_data(template, [sample], rollout_id=7, evaluation=False, args=args)
    store, _, _ = rollout_store(args)
    store.release_publications([original.manifest])
    store.seal()
    store.collect_garbage()
    with RolloutArchive(template.format(rollout_id=7)) as archive:
        assert archive.keys() == [("sample:42", "prompt:21")]
        [restored] = archive.load_samples(sample_key="sample:42", task_key="prompt:21")
        assert not hasattr(restored, "_queue_lease") and not hasattr(restored, "_queue_source_positions")
        assert isinstance(restored.rollout_routed_experts, TensorRef)
        assert restored.rollout_routed_experts.record_ref == sample.rollout_routed_experts.record_ref
        assert torch.equal(restored.rollout_routed_experts.load(), tensor)
        with pytest.raises(KeyError):
            archive.load_samples(sample_key="sample:404")
        legacy = tmp_path / "export.pt"
        archive.export_pt(legacy)
        [loaded] = load_debug_rollout_data(template, rollout_id=7)
        assert loaded.tokens == restored.tokens
        archive.release()
    store.collect_garbage()
    [exported] = load_debug_rollout_data(str(legacy), rollout_id=7)
    assert torch.equal(exported.rollout_routed_experts, tensor)
    with pytest.raises(FileExistsError):
        save_debug_rollout_data(template, [sample], rollout_id=7, evaluation=False, args=args)


def test_archive_index_reads_only_selected_chunk_and_preserves_duplicate_keys(args, tmp_path, monkeypatch):
    from slime.data.archive import RolloutArchive

    samples = [Sample(index=i, tokens=[i]) for i in range(130)]
    samples[129].index = 128  # Compact trajectories can reuse a logical sample ID.
    path = tmp_path / "indexed.straw.json"
    RolloutArchive.save(path, samples, rollout_id=0, args=args)
    with RolloutArchive(path) as archive:
        read = []
        load = archive.codec.load

        def tracked(ref, **kwargs):
            if not kwargs:
                read.append(ref)
            return load(ref, **kwargs)

        monkeypatch.setattr(archive.codec, "load", tracked)
        assert [s.tokens for s in archive.load_samples(sample_key="sample:128")] == [[128], [129]]
        assert len(read) == 1


@pytest.mark.parametrize("start_rollout_id", [None, 7])
@pytest.mark.parametrize("archive_kind", ["reference", "chunks", "standalone"])
def test_debug_archive_replay_reuses_records_and_isolates_training(
    args, tmp_path, monkeypatch, start_rollout_id, archive_kind
):
    import copy

    import ray
    from straw.tensor import TensorRef

    from slime.data.archive import RolloutArchive
    from slime.data.batch_builder import BatchBuilder
    from slime.data.codec import SampleCodec
    from slime.data.transport import rollout_store
    from slime.ray.rollout import RolloutManager
    from slime.rollout.base_types import iter_samples
    from slime.utils.data import process_rollout_data

    args.rollout_queue_run_id = "source-run"
    samples = [Sample(index=i, rollout_id=i, tokens=[1, 2, 3], response_length=2, reward=0.5) for i in range(2)]
    for sample in samples:
        sample.rollout_routed_experts = torch.zeros((2, 1, 1), dtype=torch.int32)
        # Archives must discard live source-queue authorization before replay.
        sample._queue_receipt = {"position": 999, "task_id": "original"}
    raw = pack_rollout_payload(samples, args, 7)
    template = str(tmp_path / "rollout_{rollout_id:07d}.straw.json")
    for step in (7, 8):
        RolloutArchive.save(
            template.format(rollout_id=step),
            samples,
            rollout_id=step,
            args=args if archive_kind != "standalone" else None,
            reference=raw if archive_kind == "reference" else None,
        )
    with RolloutArchive(template.format(rollout_id=7)) as archive:
        tensor_records = [s.rollout_routed_experts.record_ref for s in archive.load_samples()]
        pool = archive.index["root"]
        run = archive.manifest.manifest.segment.run_id
    replay_args = SimpleNamespace(
        **{**vars(args), "rollout_data_dir": str(tmp_path / "unused-pool"), "rollout_queue_run_id": "unused-run"},
        load_debug_rollout_data=template,
        load_debug_rollout_data_subsample=None,
        start_rollout_id=start_rollout_id,
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        reward_key=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        use_score_centering=False,
        use_rollout_routing_replay=False,
        num_experts=1,
        global_batch_size=2,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        balance_data=False,
        balance_by_flops=False,
    )
    resolve_rollout_data_dir(replay_args)
    assert replay_args.rollout_data_dir == pool
    assert replay_args.rollout_queue_run_id == run
    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(ray, "put", lambda value: value)
    with closing(RolloutQueueController(args)) as original:
        original.begin_collection("unfinished")
        source_tasks = copy.deepcopy(original.queue.tasks)
        for _ in range(2):  # Replaying again must start another independent queue.
            with closing(RolloutQueueController(replay_args)) as replay:
                assert replay.queue.queue_id != original.queue.queue_id
                handle = SimpleNamespace(
                    **{
                        name: SimpleNamespace(remote=getattr(replay, name))
                        for name in (
                            "begin_collection",
                            "complete",
                            "batch",
                            "plan_batch",
                            "ready_batch",
                            "finish_batch",
                        )
                    }
                )
                manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
                manager.serving = None
                manager.args, manager.controller = replay_args, handle
                builder = manager.batch_builder = BatchBuilder(replay_args, controller=handle)
                builder.train_parallel_config = dict(
                    dp_size=1, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1
                )
                for step in (7, 8):
                    builder.rollout_id = step
                    with monkeypatch.context() as guard:
                        guard.setattr(
                            SampleCodec, "_prepare_sample", lambda *a: pytest.fail("republished archived Sample")
                        )
                        guard.setattr(TensorRef, "load", lambda *a, **kw: pytest.fail("materialized archived tensor"))
                        store, _, _ = rollout_store(replay_args)
                        written = store.metrics["payload_bytes"]
                        loaded, metrics = manager._get_rollout_data(step)
                        assert metrics is None and [s.index for s in loaded] == [0, 1]
                        assert all(not hasattr(s, "_queue_receipt") for s in loaded)
                        if step == 7:
                            assert [s.rollout_routed_experts.record_ref for s in loaded] == tensor_records
                        assert [s.index for s in iter_samples(load_rollout_samples(builder.raw_ref))] == [0, 1]
                        assert store.metrics["payload_bytes"] - written < 10000
                        assert builder.begin(loaded) is None
                        assert replay.batch(builder.batch_id)["input_positions"] == [2 * (step - 7)]
                        refs = builder.split_by_dp(builder.convert(loaded))
                    batch = process_rollout_data(refs, 0, 1)
                    assert [t.tolist() for t in batch["tokens"]] == [[1, 2, 3], [1, 2, 3]]
                    assert [box.inner for box in builder.begin(loaded)] == [box.inner for box in refs]
                    builder.training_completed(step)
                assert replay.training_state()["processed_cursor"] == 4
            assert original.queue.tasks == source_tasks
    assert not (tmp_path / "unused-pool").exists()


@pytest.mark.parametrize("different", ["pool", "run"])
def test_debug_archive_replay_rejects_changing_storage(args, tmp_path, different):
    from slime.data.archive import RolloutArchive
    from slime.ray.rollout import RolloutManager

    template = str(tmp_path / "rollout_{rollout_id}.straw.json")
    samples = [Sample(index=0, tokens=[1, 2], response_length=1)]
    RolloutArchive.save(template.format(rollout_id=0), samples, rollout_id=0, args=args)
    other = SimpleNamespace(**vars(args))
    if different == "pool":
        other.rollout_data_dir = str(tmp_path / "another-pool")
    else:
        other.rollout_queue_run_id = "another-run"
    RolloutArchive.save(template.format(rollout_id=1), samples, rollout_id=1, args=other)
    args.load_debug_rollout_data = template
    args.load_debug_rollout_data_subsample = None
    args.start_rollout_id = 0
    resolve_rollout_data_dir(args)
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.serving = None
    manager.args = args
    with pytest.raises(ValueError, match="same straw storage pool and run"):
        manager._get_rollout_data(1)
    assert args.rollout_data_dir == str(tmp_path)
    assert args.rollout_queue_run_id == "rollout"


def test_straw_debug_archive_uses_existing_train_only_conversion(args, tmp_path):
    from slime.data.batch_builder import BatchBuilder
    from slime.observability.rollout_data_utils import load_debug_rollout_data, save_debug_rollout_data

    args.custom_reward_post_process_path = args.custom_convert_samples_to_train_data_path = None
    args.reward_key = None
    args.advantage_estimator = "grpo"
    args.rewards_normalization = False
    args.use_score_centering = args.use_rollout_routing_replay = False
    sample = Sample(index=4, tokens=[1, 2, 3], response_length=2, reward=0.5, loss_mask=[1, 0])
    paths = [str(tmp_path / "rollout_{rollout_id}.pt"), str(tmp_path / "rollout_{rollout_id}.straw.json")]
    batches = []
    for path in paths:
        save_debug_rollout_data(path, [sample], rollout_id=7, evaluation=False, args=args)
        builder = BatchBuilder(args)
        loaded = load_debug_rollout_data(path, rollout_id=7)
        assert builder.begin(loaded) is None
        batches.append(builder.convert(loaded))
    assert batches[0] == batches[1]
    # A real CPU optimizer step on either loader's output must match.
    weights = []
    for batch in batches:
        model = torch.nn.Embedding(4, 1)
        torch.nn.init.ones_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loss = model(torch.tensor(batch["tokens"][0])).sum() * batch["rewards"][0]
        loss.backward()
        optimizer.step()
        weights.append(model.weight.detach().clone())
    torch.testing.assert_close(*weights)


@pytest.mark.parametrize("step", [0, 7])
def test_restore_keeps_model_and_weight_version_when_source_is_corrupt(tmp_path, step, caplog):
    import json

    from slime.data.checkpoint import commit_checkpoint, resolve_checkpoint

    parent = tmp_path / "parent"
    model = parent / f"iter_{step:07d}"
    model.mkdir(parents=True)
    (model / "weights.pt").write_bytes(b"model-and-optimizer")
    (parent / "latest_checkpointed_iteration.txt").write_text(str(step))
    rollout = parent / "rollout"
    rollout.mkdir()
    for name in ("queue_state", "builder_state"):
        (rollout / f"{name}_{step}.json").write_text(json.dumps({"test": name}))
    args = SimpleNamespace(save=str(parent), rollout_data_dir=str(tmp_path / "pool"), rollout_queue_run_id="run")
    commit_checkpoint(args, step, model_args=[args])
    restore = SimpleNamespace(
        rollout_data_transport="straw",
        load=str(parent),
        save=str(tmp_path / "child"),
        rollout_data_dir=None,
        rollout_queue_run_id="run",
        ckpt_step=step,
        start_rollout_id=None,
    )
    restore, _ = resolve_checkpoint(restore)
    assert restore.ckpt_step == step and restore.start_rollout_id == step + 1
    assert restore.update_weight_start_version == step + 1
    assert restore.rollout_data_dir == args.rollout_data_dir
    assert not (tmp_path / "child").exists()  # Selection does not mutate the parent or create a job.
    (rollout / f"queue_state_{step}.json").write_text("changed")
    restore, plan = resolve_checkpoint(restore)
    assert plan.mode == "empty"
    assert restore.ckpt_step == step and restore.update_weight_start_version == step + 1
    assert "Cannot restore rollout checkpoint" in caplog.text


@pytest.mark.parametrize("fail_at", [None, "actor", "critic", "rollout"])
@pytest.mark.parametrize("start", [0, 8])
def test_training_commits_only_after_save_calls_return(tmp_path, monkeypatch, fail_at, start):
    import importlib.util
    import json
    from unittest.mock import Mock

    # Exercise the real training loop with CPU stand-ins for the GPU services.
    # Argument parsing is not used here and must not pull in SGLang on CPU CI.
    monkeypatch.setitem(sys.modules, "slime.utils.arguments", SimpleNamespace(parse_args=None))
    spec = importlib.util.spec_from_file_location("checkpoint_train", Path(__file__).parents[1] / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = SimpleNamespace(
        save=str(tmp_path),
        rollout_data_dir=str(tmp_path / "pool"),
        rollout_data_transport="straw",
        release_train=False,
        offload_rollout=False,
        offload_train=False,
        check_weight_update_equal=False,
        num_rollout=start + 3,
        start_rollout_id=start,
        eval_interval=None,
        save_interval=1,
        use_critic=True,
        num_critic_only_steps=0,
        debug_train_only=False,
        debug_rollout_only=False,
    )
    saved = []

    def save_model(role, directory, step, *, force_sync):
        assert force_sync
        saved.append(role)
        if fail_at == role:
            raise OSError(f"{role} save failed")
        model = directory / f"iter_{step:07d}"
        model.mkdir(parents=True)
        (model / "weights.pt").write_bytes(role.encode())

    actor, critic = Mock(), Mock()
    actor.update_weights.return_value = None
    actor.args = SimpleNamespace(save=str(tmp_path))
    critic.args = SimpleNamespace(save=str(tmp_path / "critic"))
    actor.save_model.side_effect = lambda step, **kw: save_model("actor", tmp_path, step, **kw)
    critic.save_model.side_effect = lambda step, **kw: save_model("critic", tmp_path / "critic", step, **kw)

    def save_rollout(step):
        saved.append("rollout")
        if fail_at == "rollout":
            raise OSError("rollout save failed")
        rollout = tmp_path / "rollout"
        rollout.mkdir(exist_ok=True)
        for name in ("queue_state", "builder_state"):
            (rollout / f"{name}_{step}.json").write_text("{}")

    manager = Mock()
    manager.save.remote.side_effect = save_rollout
    manager.get_weight_version.remote.side_effect = lambda: start + actor.update_weights.call_count
    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module, "create_training_models", lambda *a: (actor, critic))
    marker = tmp_path / "rollout" / f"committed_{start}.json"
    if fail_at:
        with pytest.raises(OSError, match=f"{fail_at} save failed"):
            module.train(args, {}, manager, None, None)
        assert saved == ["actor", "critic", "rollout"][: ["actor", "critic", "rollout"].index(fail_at) + 1]
        assert not marker.exists()
    else:
        module.train(args, {}, manager, None, None)
        assert saved == ["actor", "critic", "rollout"] * 3
        assert actor.update_weights.call_count == 4  # Initial sync, then once per rollout.
        for step in range(start, start + 3):
            checkpoint = json.loads((tmp_path / "rollout" / f"committed_{step}.json").read_text())
            assert checkpoint["weight_version"] == step + 1
            assert set(checkpoint["files"]) == {
                f"iter_{step:07d}/weights.pt",
                f"critic/iter_{step:07d}/weights.pt",
                f"rollout/queue_state_{step}.json",
                f"rollout/builder_state_{step}.json",
            }


@pytest.mark.parametrize("mode", ["nccl", "disk", "release"])
def test_disk_weight_updates_do_not_require_actor_return_values(tmp_path, monkeypatch, mode):
    from unittest.mock import Mock

    from slime.ray.actor_group import RayTrainGroup

    args = SimpleNamespace(
        update_weight_start_version=12,
        update_weight_mode="full",
        update_weight_transport="nccl" if mode == "nccl" else "disk",
        update_weight_disk_dir=str(tmp_path / "weights"),
        release_train=mode == "release",
        save=str(tmp_path / "model"),
        no_save_optim=False,
    )
    group = RayTrainGroup(args, 1, 1, pg=None)
    worker = Mock()
    worker.update_weights.remote.return_value = None
    worker.save_model.remote.return_value = None
    worker.init.remote.return_value = 8
    group._actor_handlers = [worker]
    monkeypatch.setattr("slime.ray.actor_group.ray.get", lambda value: value)
    reloaded = []
    monkeypatch.setattr(
        group, "_reload_rollout_weights_from_disk", lambda path, version: reloaded.append((path, version))
    )
    monkeypatch.setattr(group, "release", lambda: group._actor_handlers.clear())
    monkeypatch.setattr(group, "_allocate_gpus_for_actor", lambda *a: group._actor_handlers.append(worker))

    for version in (13, 14, 15, 16):
        assert group.update_weights() is None
        if mode == "release" and not group._actor_handlers:
            assert group.create() == [8]
            assert worker.init.remote.call_args.args[0].update_weight_start_version == version
        assert group.save_model(7, force_sync=True) is None
    expected = (
        []
        if mode == "nccl"
        else [(tmp_path / "weights" / f"weight_v{version:06d}", str(version)) for version in (13, 14, 15, 16)]
    )
    assert reloaded == expected


@pytest.fixture
def disk_reload(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from slime.ray.actor_group import RayTrainGroup

    # A remote call can fail at dispatch or return a ref that fails only at ray.get.
    def get(refs, *, timeout=None):
        if isinstance(refs, list):
            return [get(ref) for ref in refs]
        if isinstance(refs, Exception):
            raise refs
        return refs

    monkeypatch.setattr("slime.ray.actor_group.ray.get", get)
    args = SimpleNamespace(
        offload_rollout=False,
        update_weight_disk_keep_files=False,
        update_weight_local_checkpoint_dir=None,
        flush_cache_interval=0,
        ci_test=True,
    )
    group = RayTrainGroup(args, 1, 1, pg=None)
    group._rollout_manager = Mock()
    engine = Mock()
    engine.get_weight_version.remote.return_value = "1"
    group._rollout_manager.get_updatable_engines_and_lock.remote.return_value = ([engine], None)
    directory = tmp_path / "weight_v000001"
    directory.mkdir()
    (directory / "weights").touch()
    return group, engine, directory


@pytest.mark.parametrize("keep", [False, True])
def test_disk_reload_skips_retired_slots(disk_reload, keep):
    from unittest.mock import call

    group, engine, directory = disk_reload
    group.args.update_weight_disk_keep_files = keep
    group.args.update_weight_local_checkpoint_dir = "/local/weights"
    group._rollout_manager.get_updatable_engines_and_lock.remote.return_value = ([engine, None], None)

    group._reload_rollout_weights_from_disk(directory, "1")

    assert engine.mock_calls == [
        call.pull_weights.remote(1),
        call.pause_generation.remote(mode="abort"),
        call.flush_cache.remote(),
        call.update_weights_from_disk.remote(model_path="/local/weights", weight_version="1", flush_cache=True),
        call.get_weight_version.remote(),
        call.continue_generation.remote(),
    ]
    assert directory.exists() == keep


@pytest.mark.parametrize("slots", [[], [None, None]])
@pytest.mark.parametrize("keep", [False, True])
def test_disk_reload_without_live_engines(disk_reload, slots, keep):
    from unittest.mock import call

    group, _, directory = disk_reload
    group.args.update_weight_disk_keep_files = keep
    group._rollout_manager.get_updatable_engines_and_lock.remote.return_value = (slots, None)

    group._reload_rollout_weights_from_disk(directory, "1")

    assert group._rollout_manager.mock_calls == [call.get_updatable_engines_and_lock.remote()]
    assert directory.exists() == keep


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize(
    "stage",
    [
        "onload_weights",
        "get_updatable_engines_and_lock",
        "pull_weights",
        "pause_generation",
        "flush_cache",
        "update_weights_from_disk",
        "get_weight_version",
    ],
)
def test_disk_reload_rpc_failure(disk_reload, stage, keep):
    group, engine, directory = disk_reload
    group.args.offload_rollout = True
    group.args.update_weight_local_checkpoint_dir = "/local/weights"
    group.args.update_weight_disk_keep_files = keep
    failure = RuntimeError(stage)
    target = group._rollout_manager if stage in ("onload_weights", "get_updatable_engines_and_lock") else engine
    getattr(target, stage).remote.return_value = failure

    with pytest.raises(RuntimeError) as exc:
        group._reload_rollout_weights_from_disk(directory, "1")

    assert exc.value is failure
    if stage in ("onload_weights", "get_updatable_engines_and_lock", "pull_weights"):
        engine.pause_generation.remote.assert_not_called()
        engine.continue_generation.remote.assert_not_called()
    else:
        engine.continue_generation.remote.assert_called_once_with()
    assert directory.exists() == keep


@pytest.mark.parametrize("keep", [False, True])
def test_disk_reload_version_mismatch(disk_reload, keep):
    group, engine, directory = disk_reload
    group.args.update_weight_disk_keep_files = keep
    engine.get_weight_version.remote.return_value = "0"

    with pytest.raises(RuntimeError, match="Weight version mismatch.*Expected: 1; engine 0: 0"):
        group._reload_rollout_weights_from_disk(directory, "1")

    engine.continue_generation.remote.assert_called_once_with()
    assert directory.exists() == keep


def test_disk_reload_partial_pause_dispatch(disk_reload):
    from unittest.mock import Mock

    group, engine, directory = disk_reload
    peer = Mock()
    untouched = Mock()
    peer.pause_generation.remote.side_effect = RuntimeError("pause failed")
    group._rollout_manager.get_updatable_engines_and_lock.remote.return_value = ([engine, peer, untouched], None)

    with pytest.raises(RuntimeError, match="pause failed"):
        group._reload_rollout_weights_from_disk(directory, "1")

    engine.pause_generation.remote.assert_called_once_with(mode="abort")
    engine.continue_generation.remote.assert_called_once_with()
    engine.update_weights_from_disk.remote.assert_not_called()
    assert not untouched.mock_calls
    assert not directory.exists()


@pytest.mark.parametrize("dispatch_error", [False, True])
def test_disk_reload_preserves_original_error_and_resumes_peers(disk_reload, dispatch_error, caplog):
    from unittest.mock import Mock

    group, engine, directory = disk_reload
    peer = Mock()
    group._rollout_manager.get_updatable_engines_and_lock.remote.return_value = ([engine, peer], None)
    failure = RuntimeError("reload failed")
    engine.update_weights_from_disk.remote.return_value = failure
    if dispatch_error:
        engine.continue_generation.remote.side_effect = RuntimeError("resume failed")
    else:
        engine.continue_generation.remote.return_value = RuntimeError("resume failed")

    with pytest.raises(RuntimeError) as exc:
        group._reload_rollout_weights_from_disk(directory, "1")

    assert exc.value is failure
    engine.continue_generation.remote.assert_called_once_with()
    peer.continue_generation.remote.assert_called_once_with()
    assert "resume failed" in caplog.text
    assert not directory.exists()


def test_disk_reload_propagates_resume_error_after_success(disk_reload):
    group, engine, directory = disk_reload
    group.args.ci_test = False
    failure = RuntimeError("resume failed")
    engine.continue_generation.remote.return_value = failure

    with pytest.raises(RuntimeError) as exc:
        group._reload_rollout_weights_from_disk(directory, "2")

    assert exc.value is failure
    engine.pause_generation.remote.assert_called_once_with(mode="in_place")
    engine.flush_cache.remote.assert_not_called()
    engine.update_weights_from_disk.remote.assert_called_once_with(
        model_path=str(directory), weight_version="2", flush_cache=False
    )
    engine.get_weight_version.remote.assert_not_called()
    assert not directory.exists()


@pytest.mark.parametrize("mode", ["straw", "object-store", "critic-only", "debug-train", "debug-rollout"])
def test_checkpoint_helper_preserves_save_modes(tmp_path, monkeypatch, mode):
    from unittest.mock import Mock

    from slime.data.checkpoint import save_checkpoint

    args = SimpleNamespace(
        rollout_data_transport="object-store" if mode == "object-store" else "straw",
        release_train=False,
        num_rollout=10,
        use_critic=mode == "critic-only",
        debug_train_only=mode == "debug-train",
        debug_rollout_only=mode == "debug-rollout",
        save=str(tmp_path),
    )
    actor, critic, manager = Mock(), Mock(), Mock()
    monkeypatch.setattr("ray.get", lambda value: value)
    # A pre-existing joint marker must not affect non-joint save modes.
    (tmp_path / "rollout").mkdir()
    (tmp_path / "rollout/committed_0.json").write_text("old")
    if mode == "straw":
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            save_checkpoint(args, 0, actor, critic, manager, actor_trains=True)
        actor.save_model.assert_not_called()
        critic.save_model.assert_not_called()
        manager.save.remote.assert_not_called()
        return
    save_checkpoint(args, 0, actor, critic, manager, actor_trains=mode != "critic-only")
    if mode == "critic-only":
        actor.save_model.assert_not_called()
        critic.save_model.assert_called_once_with(0, force_sync=True)
    else:
        actor.save_model.assert_called_once_with(0, force_sync=False)
        critic.save_model.assert_not_called()
    manager.save.remote.assert_called_once_with(0)
    assert (tmp_path / "rollout/committed_0.json").read_text() == "old"


@pytest.mark.parametrize("omitted", ["no_save_optim", "no_save_rng"])
def test_checkpoint_retains_critic_save_policy(tmp_path, omitted):
    import json

    from slime.data.checkpoint import commit_checkpoint, resolve_checkpoint

    root, pool = tmp_path / "run", tmp_path / "pool"
    _checkpoint_fixture(root, 0, pool, queue=False)
    _checkpoint_fixture(root / "critic", 0, pool, queue=False)
    for name in ("queue_state", "builder_state"):
        (root / "rollout" / f"{name}_0.json").write_text("{}")
    args = SimpleNamespace(save=str(root), rollout_data_dir=str(pool))
    critic = SimpleNamespace(save=str(root / "critic"), **{omitted: True})
    commit_checkpoint(args, 0, model_args=[args, critic])
    assert not json.loads((root / "rollout/committed_0.json").read_text())["resumable"]
    with pytest.raises(ValueError, match="omitted optimizer/RNG"):
        resolve_checkpoint(_checkpoint_args(root, tmp_path / "child", step=0))


def test_stateless_checkpoint_requires_scheduler_and_allows_optimizer_omission(tmp_path):
    import json

    from slime.data.checkpoint import commit_checkpoint, resolve_checkpoint

    root, pool = tmp_path / "run", tmp_path / "pool"
    _checkpoint_fixture(root, 0, pool, queue=False)
    for name in ("queue_state", "builder_state"):
        (root / "rollout" / f"{name}_0.json").write_text("{}")
    args = SimpleNamespace(save=str(root), rollout_data_dir=str(pool), use_stateless_adam=True, no_save_optim=True)
    with pytest.raises(ValueError, match="Missing stateless Adam scheduler"):
        commit_checkpoint(args, 0, model_args=[args])
    scheduler = root / "iter_0000000/opt_param_scheduler.pt"
    torch.save({"num_steps": 16}, scheduler)
    commit_checkpoint(args, 0, model_args=[args])
    committed = json.loads((root / "rollout/committed_0.json").read_text())
    assert committed["resumable"]
    assert "iter_0000000/opt_param_scheduler.pt" in committed["files"]
    restored = _checkpoint_args(root, tmp_path / "child", step=0)
    restored.use_stateless_adam = restored.no_load_optim = True
    restored, plan = resolve_checkpoint(restored)
    assert plan.mode == "rewind"
    scheduler.unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="opt_param_scheduler"):
        resolve_checkpoint(_checkpoint_args(root, tmp_path / "broken", step=0))


def _checkpoint_fixture(root, step, pool, *, queue=True):
    """Write real joint-commit metadata around tiny model payload fixtures."""
    import json

    from slime.data.checkpoint import commit_checkpoint

    model = root / f"iter_{step:07d}"
    model.mkdir(parents=True, exist_ok=True)
    (model / "weights.pt").write_bytes(f"model-{root.name}-{step}".encode())
    (root / "latest_checkpointed_iteration.txt").write_text(str(step))
    rollout = root / "rollout"
    rollout.mkdir(exist_ok=True)
    if queue:
        for name in ("queue_state", "builder_state"):
            (rollout / f"{name}_{step}.json").write_text(json.dumps({"test": name}))
        args = SimpleNamespace(save=str(root), rollout_data_dir=str(pool), rollout_queue_run_id="rollout")
        commit_checkpoint(args, step, model_args=[args])


def _checkpoint_args(load, save, *, step=None):
    return SimpleNamespace(
        rollout_data_transport="straw",
        load=str(load) if load is not None else None,
        save=str(save),
        ckpt_step=step,
        start_rollout_id=None,
        rollout_data_dir=None,
    )


def test_checkpoint_restart_keeps_directory_and_removes_future(tmp_path):
    from slime.data.checkpoint import resolve_checkpoint
    from slime.data.rewind import discard_future

    root, pool = tmp_path / "run", tmp_path / "pool"
    _checkpoint_fixture(root, 16, pool)
    _checkpoint_fixture(root, 17, pool)
    for _ in range(2):
        args, plan = resolve_checkpoint(_checkpoint_args(root, root, step=16))
        assert args.ckpt_step == 16 and args.start_rollout_id == 17
        assert plan.mode == "rewind" and args.save == args.load == str(root)
        assert (root / "rollout/committed_17.json").exists()  # Resolution is read-only.
        with closing(RolloutQueueController(args, restore_plan=plan)) as controller:
            discard_future(args, controller.store, 16)
            controller._finish_restore()
            assert not (root / "rollout/committed_17.json").exists()
            assert not (root / "rollout/queue_state_17.json").exists()
            assert not (root / "rollout/builder_state_17.json").exists()
            assert (root / "rollout/committed_16.json").exists()
            assert (root / "latest_checkpointed_iteration.txt").read_text() == "16"
            _checkpoint_fixture(root, 17, pool)
        assert not (root / "branches").exists()
        assert not (root / "rollout/current.json").exists()
        assert not (root / "rollout/branch.json").exists()
    (root / "latest_checkpointed_iteration.txt").write_text("18")
    resumed, _ = resolve_checkpoint(_checkpoint_args(root, root))
    assert resumed.load == resumed.save == str(root) and resumed.ckpt_step == 17


def test_interrupted_cleanup_retries_selected_boundary_before_inspecting_future(tmp_path, monkeypatch):
    from slime.data.checkpoint import resolve_checkpoint
    from slime.data.rewind import discard_future

    root, pool = tmp_path / "run", tmp_path / "pool"
    _checkpoint_fixture(root, 16, pool)
    _checkpoint_fixture(root, 17, pool)
    args, plan = resolve_checkpoint(_checkpoint_args(root, root, step=16))
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if path.name == "builder_state_17.json":
            raise OSError("cleanup interrupted")

    with closing(RolloutQueueController(args, restore_plan=plan)) as controller:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", interrupt)
            with pytest.raises(OSError, match="cleanup interrupted"):
                discard_future(args, controller.store, 16)
    # The future marker now points at an incomplete checkpoint. Its contents
    # must not override the durable rollback request on a plain restart.
    resumed, plan = resolve_checkpoint(_checkpoint_args(root, root))
    assert resumed.ckpt_step == 16 and resumed.start_rollout_id == 17
    with closing(RolloutQueueController(resumed, restore_plan=plan)) as controller:
        discard_future(resumed, controller.store, 16)
        controller._finish_restore()
    assert not (root / "rollout/committed_17.json").exists()
    assert (root / "rollout/committed_16.json").exists()


def test_explicit_commit_selection(tmp_path):
    from slime.data.checkpoint import resolve_checkpoint

    root, pool = tmp_path / "run", tmp_path / "pool"
    _checkpoint_fixture(root, 1, pool)
    _checkpoint_fixture(root, 3, pool)
    exact, _ = resolve_checkpoint(_checkpoint_args(root / "rollout/committed_3.json", root))
    assert exact.load == exact.save == str(root) and exact.ckpt_step == 3
    with pytest.raises(ValueError, match="differs"):
        resolve_checkpoint(_checkpoint_args(root / "rollout/committed_3.json", root, step=1))


def test_edited_tracker_rolls_back_and_explicit_step_takes_precedence(tmp_path):
    from slime.data.checkpoint import resolve_checkpoint

    root, pool = tmp_path / "run", tmp_path / "pool"
    for step in (0, 1, 2):
        _checkpoint_fixture(root, step, pool)
    (root / "latest_checkpointed_iteration.txt").write_text("0")
    args, _ = resolve_checkpoint(_checkpoint_args(root, root))
    assert args.ckpt_step == 0 and args.start_rollout_id == 1
    explicit, _ = resolve_checkpoint(_checkpoint_args(root, root, step=1))
    assert explicit.ckpt_step == 1 and explicit.save == str(root)
    (root / "latest_checkpointed_iteration.txt").write_text("3\n")
    latest, _ = resolve_checkpoint(_checkpoint_args(root, root))
    assert latest.ckpt_step == 2 and latest.load == str(root)


def test_edited_tracker_with_missing_queue_snapshot_starts_empty(tmp_path):
    from slime.data.checkpoint import resolve_checkpoint

    root, pool = tmp_path / "run", tmp_path / "pool"
    _checkpoint_fixture(root, 1, pool, queue=False)
    _checkpoint_fixture(root, 2, pool)
    (root / "latest_checkpointed_iteration.txt").write_text("1")
    args = _checkpoint_args(root, root)
    args, plan_args = resolve_checkpoint(args)
    assert args.ckpt_step == 1 and (plan_args.mode == "empty")
    assert args.update_weight_start_version == 2
    (root / "latest_checkpointed_iteration.txt").write_text("0")
    with pytest.raises(ValueError, match="No committed"):
        resolve_checkpoint(_checkpoint_args(root, root))


def test_restart_before_first_new_commit_keeps_selected_checkpoint(tmp_path):
    from slime.data.checkpoint import resolve_checkpoint

    parent, child = tmp_path / "parent", tmp_path / "child"
    _checkpoint_fixture(parent, 7, tmp_path / "pool")
    args = _checkpoint_args(parent, child, step=7)
    args, plan_args = resolve_checkpoint(args)
    with closing(RolloutQueueController(args, restore_plan=plan_args)):
        pass  # Crash before the child has produced a complete checkpoint.
    again = _checkpoint_args(child, child)
    again, _ = resolve_checkpoint(again)
    assert again.load == str(parent) and again.ckpt_step == 7
    assert Path(again.save) == child


def test_initial_run_recovers_wal_without_queue_flags(tmp_path):
    from slime.data.checkpoint import resolve_checkpoint

    root = tmp_path / "run"
    first = _checkpoint_args(None, root)
    first.hf_checkpoint = "initial-model"
    first, plan_first = resolve_checkpoint(first)
    first.rollout_data_dir = str(root / "rollout_data")
    with closing(RolloutQueueController(first, restore_plan=plan_first)):
        pass
    for load in (root, None):
        again = _checkpoint_args(load, root)
        again.hf_checkpoint = "initial-model"
        again, plan_again = resolve_checkpoint(again)
        assert (plan_again.mode == "resume") and not (plan_again.mode == "rewind")
        assert (plan_again.queue_id) == (plan_first.queue_id)
        assert again.load is None and again.save == first.save
        assert again.rollout_data_dir == first.rollout_data_dir
    changed = _checkpoint_args(root, root)
    changed.hf_checkpoint = "different-model"
    with pytest.raises(ValueError, match="Initial model/input"):
        changed, _ = resolve_checkpoint(changed)


def test_checkpoint_directory_lock_and_stale_selection(tmp_path):
    from slime.data.checkpoint import resolve_checkpoint

    root = tmp_path / "run"
    _checkpoint_fixture(root, 1, tmp_path / "pool")
    first, stale = (_checkpoint_args(root, root) for _ in range(2))
    first, plan_first = resolve_checkpoint(first)
    stale, plan_stale = resolve_checkpoint(stale)
    with closing(RolloutQueueController(first, restore_plan=plan_first)):
        with pytest.raises(RuntimeError, match="Another training job"):
            with closing(RolloutQueueController(stale, restore_plan=plan_stale)):
                pytest.fail("Concurrent job acquired the save directory")
    with pytest.raises(RuntimeError, match="changed during startup"):
        with closing(RolloutQueueController(stale, restore_plan=plan_stale)):
            pytest.fail("Stale selection replaced the current session")
    # Both failed constructors must release their descriptors, even while their
    # exceptions may still be retained by the caller.
    again = _checkpoint_args(root, root)
    again, plan_again = resolve_checkpoint(again)
    with closing(RolloutQueueController(again, restore_plan=plan_again)):
        pass


@pytest.mark.parametrize("stage", ["publication", "coordinator", "after_coordinator"])
def test_checkpoint_lock_released_when_controller_initialization_fails(tmp_path, monkeypatch, stage):
    from slime.data import queue_data_source
    from slime.data.checkpoint import resolve_checkpoint

    root = tmp_path / "run"
    args = _checkpoint_args(None, root)
    args, plan_args = resolve_checkpoint(args)

    def fail(*args, **kwargs):
        raise OSError("interrupted controller initialization")

    with monkeypatch.context() as patch:
        if stage == "publication":
            patch.setattr(queue_data_source, "write_report", fail)
        elif stage == "coordinator":
            patch.setattr(queue_data_source.Coordinator, "__init__", fail)
        else:
            patch.setattr(RolloutQueueController, "_start_gc", fail)
        with pytest.raises(OSError, match="interrupted controller initialization") as error:
            RolloutQueueController(args, restore_plan=plan_args)
    # Keep the failed constructor's traceback alive: release cannot rely on GC.
    assert error.value.__traceback__ is not None
    again = _checkpoint_args(None, root)
    again, plan_again = resolve_checkpoint(again)
    with closing(RolloutQueueController(again, restore_plan=plan_again)):
        pass


def test_checkpoint_lock_covers_cleanup_and_releases_on_seal_failure(tmp_path, monkeypatch):
    from slime.data.checkpoint import resolve_checkpoint

    root = tmp_path / "run"
    args = _checkpoint_args(None, root)
    args, plan_args = resolve_checkpoint(args)
    controller = RolloutQueueController(args, restore_plan=plan_args)
    again = _checkpoint_args(None, root)
    again, plan_again = resolve_checkpoint(again)

    def fail_seal():
        with pytest.raises(RuntimeError, match="Another training job"):
            RolloutQueueController(again, restore_plan=plan_again)
        raise OSError("seal failed")

    with monkeypatch.context() as patch:
        patch.setattr(controller.store, "seal", fail_seal)
        with pytest.raises(OSError, match="seal failed"):
            controller.close()
    with closing(RolloutQueueController(again, restore_plan=plan_again)):
        pass


def test_checkpoint_lock_released_when_controller_process_is_killed(tmp_path):
    import select

    from slime.data.checkpoint import resolve_checkpoint

    root = tmp_path / "run"
    args = _checkpoint_args(None, root)
    args, plan_args = resolve_checkpoint(args)
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            """
import pickle, sys
from slime.data.queue_data_source import RolloutQueueController

args, plan_args = pickle.load(sys.stdin.buffer)
controller = RolloutQueueController(args, restore_plan=plan_args)
print("ready", flush=True)
sys.stdin.buffer.read(1)
""",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        pickle.dump((args, plan_args), process.stdin)
        process.stdin.flush()
        assert select.select([process.stdout], [], [], 60)[0], "Controller did not start"
        assert process.stdout.readline() == b"ready\n"
        again = _checkpoint_args(None, root)
        again, plan_again = resolve_checkpoint(again)
        with pytest.raises(RuntimeError, match="Another training job"):
            RolloutQueueController(again, restore_plan=plan_again)
    finally:
        process.kill()
        process.wait(timeout=30)
        process.stdin.close()
        process.stdout.close()
        process.stderr.close()
    # No close() ran in the killed process; the kernel must release its lock.
    with closing(RolloutQueueController(again, restore_plan=plan_again)):
        pass


@pytest.mark.parametrize("has_cursor", [False, True])
def test_missing_queue_snapshot_starts_empty_without_touching_old_model(tmp_path, has_cursor, caplog):
    from slime.data.checkpoint import resolve_checkpoint

    root = tmp_path / "legacy"
    _checkpoint_fixture(root, 7, tmp_path / "pool", queue=False)
    cursor = root / "rollout/global_dataset_state_dict_7.pt"
    if has_cursor:
        torch.save({"sample_offset": 30}, cursor)
    before = (root / "iter_0000007/weights.pt").read_bytes()
    args = _checkpoint_args(root, root, step=7)
    args, plan_args = resolve_checkpoint(args)
    assert (plan_args.mode == "empty") and not (plan_args.mode == "rewind")
    assert plan_args.dataset_cursor == (str(cursor) if has_cursor else None)
    assert args.start_rollout_id == 8 and args.load == str(root)
    assert Path(args.save) == root
    assert "new empty queue" in caplog.text
    if not has_cursor:
        assert "offset 0" in caplog.text
    with closing(RolloutQueueController(args, restore_plan=plan_args)):
        pass
    resumed = _checkpoint_args(root, root)
    resumed, plan_resumed = resolve_checkpoint(resumed)
    assert (plan_resumed.mode == "empty") and resumed.ckpt_step == 7
    assert (root / "iter_0000007/weights.pt").read_bytes() == before


def test_broken_rollout_falls_back_but_missing_model_still_fails(tmp_path, caplog):
    from slime.data.checkpoint import resolve_checkpoint

    root = tmp_path / "legacy"
    with pytest.raises(FileNotFoundError, match="model checkpoint tracker"):
        resolve_checkpoint(_checkpoint_args(root, tmp_path / "absent", step=7))
    _checkpoint_fixture(root, 7, tmp_path / "pool", queue=False)
    with pytest.raises(FileNotFoundError, match="model checkpoint"):
        resolve_checkpoint(_checkpoint_args(root, tmp_path / "missing", step=8))
    (root / "rollout/queue_state_7.json").write_text("{}")
    _, plan = resolve_checkpoint(_checkpoint_args(root, tmp_path / "broken", step=7))
    assert plan.mode == "empty"
    _checkpoint_fixture(root, 9, tmp_path / "pool")
    (root / "rollout/queue_state_9.json").unlink()
    _, plan = resolve_checkpoint(_checkpoint_args(root, tmp_path / "lost", step=9))
    assert plan.mode == "empty"
    assert "Cannot restore rollout checkpoint" in caplog.text
    (root / "iter_0000009/weights.pt").unlink()
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(_checkpoint_args(root, tmp_path / "missing-model", step=9))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
