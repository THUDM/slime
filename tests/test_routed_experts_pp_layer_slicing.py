"""CPU checks for PP/VPP local layer_ids slicing in R3 routing replay."""

import ast
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import _cp_dist_helpers  # noqa: F401
import pytest
import torch
from straw import SharedFilesystemStore
from straw.tensor import TensorRef, publish_tensors

from slime.backends.megatron_utils import cp_utils
from slime.backends.megatron_utils.cp_utils import prepare_routed_experts_for_routing_replay
from slime.utils.routed_experts import (
    RoutedExpertsLayerRef,
    RoutedExpertsMicrobatch,
    RoutedExpertsMicrobatchPrefetcher,
)

NUM_GPUS = 0


@pytest.fixture(autouse=True)
def cpu_allocations(monkeypatch):
    empty = torch.empty

    def unpinned(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", unpinned)


@pytest.mark.parametrize("backend", ["straw", "resident", "mixed"])
@pytest.mark.parametrize("layer_ids", [(2, 3, 4), (0, 2, 5)])
@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("allgather_cp", [False, True])
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.uint8])
def test_layer_ids_slicing_matches_full_prepare_bit_for_bit(
    tmp_path, monkeypatch, backend, layer_ids, cp_size, allgather_cp, sequence_parallel, dtype
):
    num_layers = 6
    topk = 2
    num_experts = 288 if dtype == torch.int32 else 251
    tensors = [
        (torch.arange(length * num_layers * topk).reshape(length, num_layers, topk) % num_experts).to(dtype)
        for length in [0, 1, 7, 33]
    ]
    tokens = [torch.arange(len(x) + 1) for x in tensors]
    if backend == "resident":
        inputs = tensors
    else:
        with SharedFilesystemStore(tmp_path / "straw", "pp-r3-test", codecs=("tensor.v1",)) as store:
            refs = publish_tensors(store, {str(i): x for i, x in enumerate(tensors)}, submission_id="r3")
        inputs = refs if backend == "straw" else [x if i % 2 else tensors[i] for i, x in enumerate(refs)]

    monkeypatch.setattr(TensorRef, "load", lambda *a, **k: pytest.fail("full straw tensor load"))
    mpu = cp_utils.mpu
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)

    for cp_rank in range(cp_size):
        monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda rank=cp_rank: rank)
        for tp_rank in range(2 if sequence_parallel else 1):
            monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda rank=tp_rank: rank, raising=False)
            kwargs = dict(
                num_experts=num_experts,
                data_pad_size_multiplier=2,
                sequence_parallel=sequence_parallel,
                allgather_cp=allgather_cp,
            )
            full = prepare_routed_experts_for_routing_replay(inputs, tokens, **kwargs)
            sliced = prepare_routed_experts_for_routing_replay(inputs, tokens, layer_ids=layer_ids, **kwargs)

            assert sliced.shape == (full.shape[0], len(layer_ids), topk)
            assert sliced.dtype == full.dtype
            assert torch.equal(sliced, full[:, list(layer_ids), :])


@pytest.mark.parametrize("bad_layer_ids", [[], [-1], [6], [0, 6]])
def test_invalid_layer_ids_rejected(monkeypatch, bad_layer_ids):
    mpu = cp_utils.mpu
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    tensor = torch.zeros((4, 6, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="layer_ids"):
        prepare_routed_experts_for_routing_replay(
            [tensor],
            [torch.arange(5)],
            num_experts=8,
            data_pad_size_multiplier=1,
            sequence_parallel=False,
            allgather_cp=False,
            layer_ids=bad_layer_ids,
        )


@pytest.mark.parametrize("disk_backed", [False, True])
def test_actor_fill_routing_replay_slices_only_local_stage_layers(tmp_path, monkeypatch, disk_backed):
    import sys
    import types

    mpu = cp_utils.mpu
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)

    num_layers = 6
    topk = 2
    routes = torch.arange(5 * num_layers * topk, dtype=torch.int32).reshape(5, num_layers, topk) % 64
    tokens = torch.arange(6)
    if disk_backed:
        with SharedFilesystemStore(tmp_path / "straw", "actor-r3-test", codecs=("tensor.v1",)) as store:
            (route_input,) = publish_tensors(store, {"r0": routes}, submission_id="r3")
    else:
        route_input = routes

    # Stub megatron transformer helpers and RoutingReplay to exercise real fill_routing_replay.
    tb_mod = types.ModuleType("megatron.core.transformer.transformer_block")
    tb_mod.get_num_layers_to_build = lambda config, vp_stage=0: 4
    tl_mod = types.ModuleType("megatron.core.transformer.transformer_layer")
    tl_mod.get_transformer_layer_offset = lambda config, vp_stage=0: 2
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", types.ModuleType("megatron.core.transformer"))
    monkeypatch.setitem(sys.modules, tb_mod.__name__, tb_mod)
    monkeypatch.setitem(sys.modules, tl_mod.__name__, tl_mod)

    class DummyReplay:
        def __init__(self):
            self.records = []

        def record(self, item):
            self.records.append(item)

    class DummyRoutingReplay:
        # Local stage covers layers 2..5 with moe_layer_freq=[0,0,1,0,1,1] -> local MoE layers [2, 4, 5].
        all_routing_replays = [DummyReplay(), DummyReplay(), DummyReplay()]
        lazy_resources = []

        @classmethod
        def register_lazy_resource(cls, resource):
            cls.lazy_resources.append(resource)

    rr_mod = types.ModuleType("slime.utils.routing_replay")
    rr_mod.RoutingReplay = DummyRoutingReplay
    monkeypatch.setitem(sys.modules, rr_mod.__name__, rr_mod)

    source_path = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/actor.py"
    tree = ast.parse(source_path.read_text())
    actor_cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MegatronTrainRayActor"
    )
    method = next(
        node for node in actor_cls.body if isinstance(node, ast.FunctionDef) and node.name == "fill_routing_replay"
    )
    isolated = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method],
        type_ignores=[],
    )
    namespace = {
        "TensorRef": TensorRef,
        "RoutedExpertsMicrobatchPrefetcher": RoutedExpertsMicrobatchPrefetcher,
        "RoutedExpertsMicrobatch": RoutedExpertsMicrobatch,
        "RoutedExpertsLayerRef": RoutedExpertsLayerRef,
        "prepare_routed_experts_for_routing_replay": prepare_routed_experts_for_routing_replay,
    }
    exec(compile(ast.fix_missing_locations(isolated), "actor.py", "exec"), namespace)
    fill_routing_replay = namespace["fill_routing_replay"]

    class DummyIterator:
        def __init__(self, rollout_data):
            self.rollout_data = rollout_data
            self.micro_batch_indices = [[0]]
            self.offset = 0

        def reset(self):
            self.offset = 0

        def get_next(self, keys):
            idx = self.micro_batch_indices[self.offset]
            self.offset += 1
            return {k: [self.rollout_data[k][i] for i in idx] for k in keys}

    config = SimpleNamespace(num_layers=num_layers, moe_layer_freq=[0, 0, 1, 0, 1, 1])
    actor = SimpleNamespace(
        model=[SimpleNamespace(module=SimpleNamespace(config=config))],
        args=Namespace(
            num_experts=64,
            data_pad_size_multiplier=1,
            sequence_parallel=False,
            allgather_cp=False,
            routing_replay_prefetch_microbatches=0,
        ),
    )
    rollout_data = {"rollout_routed_experts": [route_input], "tokens": [tokens]}
    iterator = DummyIterator(rollout_data)

    fill_routing_replay(actor, [iterator], [1], rollout_data)

    expected_full = prepare_routed_experts_for_routing_replay(
        [routes],
        [tokens],
        num_experts=64,
        data_pad_size_multiplier=1,
        sequence_parallel=False,
        allgather_cp=False,
    )
    local_layer_ids = [2, 4, 5]

    if disk_backed:
        from slime.utils import accelerator

        monkeypatch.setattr(accelerator, "current_device", lambda: torch.device("cpu"))
        for replay_idx, global_layer_id in enumerate(local_layer_ids):
            ref = DummyRoutingReplay.all_routing_replays[replay_idx].records[0]
            assert isinstance(ref, RoutedExpertsLayerRef)
            cpu_buf = ref.source._get_cpu_tensor()
            assert cpu_buf.shape == (expected_full.shape[0], len(local_layer_ids), topk)
            materialized = ref.materialize_for_routing_replay("forward")
            assert torch.equal(materialized, expected_full[:, global_layer_id])
        for res in DummyRoutingReplay.lazy_resources:
            res.close()
    else:
        for replay_idx, global_layer_id in enumerate(local_layer_ids):
            rec = DummyRoutingReplay.all_routing_replays[replay_idx].records[0]
            # The underlying storage must only hold len(local_layer_ids) layers, not all 6.
            assert rec.untyped_storage().nbytes() == (
                expected_full.shape[0] * len(local_layer_ids) * topk * rec.element_size()
            )
            assert torch.equal(rec, expected_full[:, global_layer_id])
