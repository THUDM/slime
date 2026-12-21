import importlib
import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest
import torch.distributed as dist

NUM_GPUS = 0


def _load_update_weight_module(monkeypatch):
    if "megatron.core" not in sys.modules:
        megatron = types.ModuleType("megatron")
        megatron.__path__ = []
        megatron_core = types.ModuleType("megatron.core")
        megatron_core.__path__ = []
        megatron_core.mpu = SimpleNamespace(
            get_data_parallel_rank=lambda with_context_parallel=True: 0,
            get_tensor_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_rank=lambda: 0,
        )
        transformer_pkg = types.ModuleType("megatron.core.transformer")
        transformer_pkg.__path__ = []
        transformer_layer = types.ModuleType("megatron.core.transformer.transformer_layer")
        transformer_layer.get_transformer_layer_offset = lambda *a, **kw: 0
        megatron.core = megatron_core
        monkeypatch.setitem(sys.modules, "megatron", megatron)
        monkeypatch.setitem(sys.modules, "megatron.core", megatron_core)
        monkeypatch.setitem(sys.modules, "megatron.core.transformer", transformer_pkg)
        monkeypatch.setitem(sys.modules, "megatron.core.transformer.transformer_layer", transformer_layer)

    if "sglang" not in sys.modules and importlib.util.find_spec("sglang") is None:
        sglang_bridge = types.ModuleType("slime.backends.megatron_utils.sglang")
        sglang_bridge.FlattenedTensorBucket = object
        sglang_bridge.MultiprocessingSerializer = object
        sglang_bridge.monkey_patch_torch_reductions = lambda: None
        sglang_bridge.quant_weight_ue8m0 = None
        sglang_bridge.transform_scale_ue8m0 = None
        sglang_bridge.should_deepgemm_weight_requant_ue8m0 = None
        monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.sglang", sglang_bridge)

    mod_name = "slime.backends.megatron_utils.update_weight.update_weight_from_tensor"
    if mod_name in sys.modules:
        return importlib.reload(sys.modules[mod_name])
    return importlib.import_module(mod_name)


@pytest.mark.unit
def test_connect_rollout_engines_does_not_recreate_ipc_groups_on_uncovered_ranks(monkeypatch):
    mod = _load_update_weight_module(monkeypatch)
    monkeypatch.setattr(mod, "configure_expert_routing", lambda **kwargs: (None, []))

    calls_by_rank = {0: [], 1: []}

    for rank in (0, 1):
        monkeypatch.setattr(
            dist,
            "new_group",
            lambda ranks=None, backend=None, _r=rank: (calls_by_rank[_r].append((list(ranks), backend)) or f"pg-{_r}"),
        )
        updater = object.__new__(mod.UpdateWeightFromTensor)
        updater.args = SimpleNamespace(actor_num_nodes=1, actor_num_gpus_per_node=2, rollout_num_gpus_per_engine=1)
        updater.rank = rank
        updater.weights_getter = lambda: []
        updater._full_param_info_buckets = None
        updater._ipc_gather_group = None
        updater._ipc_gather_groups_created = False
        updater._ipc_gather_src = None
        updater._ipc_engine = None
        updater._model_update_groups = None

        # Only rank 0 is covered by the single colocated engine; rank 1 stays uncovered (_ipc_gather_group is None).
        updater.connect_rollout_engines(
            rollout_engines=["engine-0"],
            rollout_engine_lock="lock",
            engine_gpu_counts=[1],
            engine_gpu_offsets=[0],
        )
        # Reconnect a second time: neither rank should re-enter dist.new_group.
        updater.connect_rollout_engines(
            rollout_engines=["engine-0-restarted"],
            rollout_engine_lock="lock",
            engine_gpu_counts=[1],
            engine_gpu_offsets=[0],
        )

    assert calls_by_rank[0] == [([0], "gloo")]
    assert calls_by_rank[1] == [([0], "gloo")]
