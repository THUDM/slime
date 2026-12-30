"""Unit tests for SglangConfig multi-model parsing with update_weights."""

import sys
import tempfile
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import yaml

NUM_GPUS = 0

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write_yaml(data: dict) -> str:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.dump(data, f)
    f.flush()
    return f.name


class TestSglangConfigUpdateWeights:
    def test_update_weights_default_true(self):
        """Models without explicit update_weights should default to True."""
        from slime.backends.sglang_utils.sglang_config import SglangConfig

        path = _write_yaml(
            {
                "sglang": [
                    {
                        "name": "actor",
                        "engine_groups": [{"worker_type": "regular", "num_gpus": 4}],
                    }
                ]
            }
        )
        config = SglangConfig.from_yaml(path)
        config.models[0].resolve(Namespace(hf_checkpoint="/tmp/hf", rollout_num_gpus_per_engine=1))
        assert len(config.models) == 1
        assert config.models[0].update_weights is True

    def test_update_weights_explicit_false(self):
        """Models with update_weights: false should be parsed correctly."""
        from slime.backends.sglang_utils.sglang_config import SglangConfig

        path = _write_yaml(
            {
                "sglang": [
                    {
                        "name": "actor",
                        "update_weights": True,
                        "engine_groups": [{"worker_type": "regular", "num_gpus": 4}],
                    },
                    {
                        "name": "ref",
                        "update_weights": False,
                        "model_path": "/path/to/ref",
                        "engine_groups": [{"worker_type": "regular", "num_gpus": 2}],
                    },
                ]
            }
        )
        config = SglangConfig.from_yaml(path)
        assert len(config.models) == 2
        assert config.models[0].name == "actor"
        assert config.models[0].update_weights is True
        assert config.models[1].name == "ref"
        assert config.models[1].update_weights is False
        assert config.models[1].model_path == "/path/to/ref"

    def test_multi_model_total_gpus(self):
        """total_num_gpus should sum across all models."""
        from slime.backends.sglang_utils.sglang_config import SglangConfig

        path = _write_yaml(
            {
                "sglang": [
                    {
                        "name": "actor",
                        "server_groups": [{"worker_type": "regular", "num_gpus": 8}],
                    },
                    {
                        "name": "ref",
                        "update_weights": False,
                        "server_groups": [{"worker_type": "regular", "num_gpus": 4}],
                    },
                ]
            }
        )
        config = SglangConfig.from_yaml(path)
        assert config.total_num_gpus == 12

    def test_config_allows_model_with_no_server_groups(self):
        """A model with no server groups can expose a router without local engines."""
        from slime.backends.sglang_utils.sglang_config import SglangConfig

        path = _write_yaml({"sglang": [{"name": "default", "server_groups": []}]})

        config = SglangConfig.from_yaml(path)

        assert len(config.models) == 1
        assert config.models[0].name == "default"
        assert config.models[0].server_groups == []
        assert config.total_num_gpus == 0


class TestZeroGpuRolloutConfig:
    def test_resolve_default_zero_gpu_config_has_no_server_groups(self):
        from slime.backends.sglang_utils.sglang_config import resolve_sglang_config

        args = Namespace(sglang_config=None, prefill_num_servers=None, rollout_num_gpus=0)

        config = resolve_sglang_config(args)

        assert len(config.models) == 1
        assert config.models[0].name == "default"
        assert config.models[0].server_groups == []
        assert config.total_num_gpus == 0

    def test_zero_gpu_config_takes_precedence_over_prefill_num_servers(self):
        from slime.backends.sglang_utils.sglang_config import resolve_sglang_config

        args = Namespace(sglang_config=None, prefill_num_servers=1, rollout_num_gpus=0)

        config = resolve_sglang_config(args)

        assert config.models[0].server_groups == []
        assert config.total_num_gpus == 0

    def test_start_rollout_servers_zero_gpu_starts_router_without_engines(self, monkeypatch):
        from slime.backends.sglang_utils import deployment

        def fake_start_router(args, *, has_pd_disaggregation=False, force_new=False):
            assert has_pd_disaggregation is False
            assert force_new is False
            return "127.0.0.1", 3456

        monkeypatch.setattr(deployment, "_start_router", fake_start_router)
        args = Namespace(
            rollout_external=False,
            sglang_config=None,
            prefill_num_servers=None,
            rollout_num_gpus=0,
            rollout_num_gpus_per_engine=1,
            num_gpus_per_node=8,
            debug_train_only=False,
            debug_rollout_only=False,
            colocate=False,
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            offload_rollout=False,
            hf_checkpoint="/tmp/hf",
        )

        servers, init_handles = deployment.start_rollout_servers(args, pg=(None, [], []))

        assert list(servers) == ["default"]
        assert init_handles == []
        server = servers["default"]
        assert server.router_ip == "127.0.0.1"
        assert server.router_port == 3456
        assert server.server_groups == []
        assert server.engines == []
        assert args.sglang_router_ip == "127.0.0.1"
        assert args.sglang_router_port == 3456
        assert args.sglang_model_routers == {"default": ("127.0.0.1", 3456)}

    def test_server_group_parallel_config_derives_tp_from_overridden_pp(self):
        from slime.backends.sglang_utils.engine_group import ServerGroup

        args = Namespace(
            num_gpus_per_node=8,
            sglang_pp_size=1,
            sglang_ep_size=32,
            sglang_moe_dp_size=1,
            sglang_moe_a2a_backend="deepep",
        )

        group = ServerGroup(
            args=args,
            pg=None,
            all_engines=[object()],
            num_gpus_per_engine=32,
            num_new_engines=1,
            sglang_overrides={"pp_size": 2},
        )

        assert group.parallel_config()["pp_size"] == 2
        assert group.parallel_config()["tp_size"] == 16

    def test_sglang_server_args_derive_tp_from_overridden_pp(self, monkeypatch):
        from slime.backends.sglang_utils.sglang_engine import _compute_server_args
        from slime.utils import accelerator

        # Device mapping is tested separately; building server args needs no GPU.
        monkeypatch.setattr(accelerator, "resolve_visible_device_id", lambda device_id: device_id)

        args = Namespace(
            hf_checkpoint="/tmp/hf",
            seed=1,
            offload_rollout=False,
            rollout_num_gpus_per_engine=32,
            num_gpus_per_node=8,
            sglang_pp_size=1,
            sglang_dp_size=16,
            sglang_ep_size=32,
            use_rollout_routing_replay=False,
            fp16=False,
        )

        kwargs, _ = _compute_server_args(
            args,
            rank=0,
            dist_init_addr="127.0.0.1:12345",
            nccl_port=12346,
            host="127.0.0.1",
            port=30000,
            base_gpu_id=0,
            sglang_overrides={"pp_size": 2},
            num_gpus_per_engine=32,
        )

        assert kwargs["pp_size"] == 2
        assert kwargs["tp_size"] == 16

    @pytest.mark.parametrize("record_type", ["dataclass", "msgspec"])
    def test_memory_saver_disables_default_breakable_prefill_cuda_graph(self, monkeypatch, record_type):
        from slime.backends.sglang_utils import sglang_engine

        monkeypatch.setattr(sglang_engine.accelerator, "resolve_visible_device_id", lambda device_id: device_id)

        @dataclass
        class CurrentServerArgs:
            enable_memory_saver: bool = False
            cuda_graph_backend_prefill: str | None = None

        @dataclass
        class LegacyServerArgs:
            enable_memory_saver: bool = False

        if record_type == "msgspec":
            import msgspec

            CurrentServerArgs = msgspec.defstruct(
                "CurrentServerArgs",
                [("enable_memory_saver", bool, False), ("cuda_graph_backend_prefill", str | None, None)],
            )
            LegacyServerArgs = msgspec.defstruct("LegacyServerArgs", [("enable_memory_saver", bool, False)])

        args = Namespace(
            hf_checkpoint="/tmp/hf",
            seed=1,
            offload_rollout=True,
            rollout_num_gpus_per_engine=1,
            num_gpus_per_node=8,
            sglang_pp_size=1,
            sglang_dp_size=1,
            sglang_ep_size=1,
            use_rollout_routing_replay=False,
            fp16=False,
        )
        compute_kwargs = {
            "rank": 0,
            "dist_init_addr": "127.0.0.1:12345",
            "nccl_port": 12346,
            "host": "127.0.0.1",
            "port": 30000,
            "base_gpu_id": 0,
        }

        monkeypatch.setattr(sglang_engine, "ServerArgs", CurrentServerArgs)
        kwargs, _ = sglang_engine._compute_server_args(args, **compute_kwargs)
        assert kwargs["cuda_graph_backend_prefill"] == "disabled"

        args.sglang_cuda_graph_backend_prefill = "full"
        kwargs, _ = sglang_engine._compute_server_args(args, **compute_kwargs)
        assert kwargs["cuda_graph_backend_prefill"] == "full"

        monkeypatch.setattr(sglang_engine, "ServerArgs", LegacyServerArgs)
        kwargs, _ = sglang_engine._compute_server_args(args, **compute_kwargs)
        assert "cuda_graph_backend_prefill" not in kwargs

    @pytest.mark.parametrize(
        "legacy_key,value,current_key,current_value",
        [
            ("cuda-graph-max-bs", 8, "cuda_graph_max_bs_decode", 8),
            ("nsa_prefill_backend", "flashmla_sparse", "dsa_prefill_backend", "flashmla_sparse"),
            ("disable_piecewise_cuda_graph", True, "cuda_graph_backend_prefill", "disabled"),
            ("disable_piecewise_cuda_graph", False, "cuda_graph_backend_prefill", "full"),
        ],
    )
    def test_legacy_yaml_overrides_remain_effective(self, monkeypatch, legacy_key, value, current_key, current_value):
        from slime.backends.sglang_utils import sglang_engine

        monkeypatch.setattr(sglang_engine.accelerator, "resolve_visible_device_id", lambda device_id: device_id)
        args = Namespace(
            hf_checkpoint="/tmp/hf",
            seed=1,
            offload_rollout=False,
            rollout_num_gpus_per_engine=1,
            num_gpus_per_node=8,
            sglang_pp_size=1,
            sglang_dp_size=1,
            sglang_ep_size=1,
            sglang_cuda_graph_max_bs_decode=32,
            sglang_cuda_graph_backend_prefill="full",
            use_rollout_routing_replay=False,
            fp16=False,
        )
        kwargs, _ = sglang_engine._compute_server_args(
            args,
            rank=0,
            dist_init_addr="127.0.0.1:12345",
            nccl_port=12346,
            host="127.0.0.1",
            port=30000,
            base_gpu_id=0,
            sglang_overrides={legacy_key: value},
        )
        fields = getattr(
            sglang_engine.ServerArgs,
            "__dataclass_fields__",
            getattr(sglang_engine.ServerArgs, "__struct_fields__", ()),
        )
        if current_key in fields:
            assert kwargs[current_key] == current_value
            assert legacy_key.replace("-", "_") not in kwargs
        else:
            assert kwargs[legacy_key.replace("-", "_")] == value

    def test_start_rollout_servers_defers_engine_wait(self, monkeypatch):
        from slime.backends.sglang_utils import deployment, disaggregation
        from slime.backends.sglang_utils.engine_group import ServerGroup

        def fake_start_router(args, *, has_pd_disaggregation=False, force_new=False):
            assert has_pd_disaggregation is False
            assert force_new is False
            return "127.0.0.1", 3456

        def fake_start_engines(self, port_cursors=None):
            self.all_engines = [object() for _ in self.all_engines]
            return [f"init-{self.rank_offset}"], port_cursors or {}

        def fail_if_waited(_refs):
            pytest.fail("regular deployment must not wait for engine initialization")

        monkeypatch.setattr(deployment, "_start_router", fake_start_router)
        monkeypatch.setattr(ServerGroup, "start_engines", fake_start_engines)
        monkeypatch.setattr(disaggregation.ray, "get", fail_if_waited)

        args = Namespace(
            rollout_external=False,
            sglang_config=None,
            prefill_num_servers=None,
            rollout_num_gpus=2,
            rollout_num_gpus_per_engine=1,
            num_gpus_per_node=8,
            debug_train_only=False,
            debug_rollout_only=False,
            colocate=False,
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            offload_rollout=False,
            hf_checkpoint="/tmp/hf",
        )

        servers, init_handles = deployment.start_rollout_servers(args, pg=(None, [], []))

        assert list(servers) == ["default"]
        assert init_handles == ["init-0"]

    def test_start_rollout_servers_routes_pd_to_disaggregated_deployment(self, monkeypatch):
        from slime.backends.sglang_utils import deployment
        from slime.backends.sglang_utils.engine_group import ServerGroup
        from slime.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig

        def fake_start_router(args, *, has_pd_disaggregation=False, force_new=False):
            assert has_pd_disaggregation is True
            assert force_new is False
            return "127.0.0.1", 3456

        def fake_resolve_sglang_config(args):
            return SglangConfig(
                models=[
                    ModelConfig(
                        name="default",
                        server_groups=[
                            ServerGroupConfig(worker_type="prefill", num_gpus=1),
                            ServerGroupConfig(worker_type="decode", num_gpus=1),
                        ],
                    )
                ]
            )

        def fake_start_engines(self, port_cursors=None):
            self.all_engines = [object() for _ in self.all_engines]
            return [f"{self.worker_type}-init-{self.rank_offset}"], port_cursors or {}

        monkeypatch.setattr(deployment, "_start_router", fake_start_router)
        monkeypatch.setattr(deployment, "resolve_sglang_config", fake_resolve_sglang_config)
        monkeypatch.setattr(ServerGroup, "start_engines", fake_start_engines)

        args = Namespace(
            rollout_external=False,
            rollout_num_gpus_per_engine=1,
            num_gpus_per_node=8,
            debug_train_only=False,
            debug_rollout_only=False,
            colocate=False,
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            offload_rollout=False,
            hf_checkpoint="/tmp/hf",
        )

        servers, init_handles = deployment.start_rollout_servers(args, pg=(None, [], []))

        groups = servers["default"].server_groups
        assert [group.worker_type for group in groups] == ["prefill", "decode"]
        assert init_handles == ["prefill-init-0", "decode-init-1"]

    def test_start_rollout_servers_waits_for_epd_encoder_before_non_encoder(self, monkeypatch):
        from slime.backends.sglang_utils import deployment, disaggregation
        from slime.backends.sglang_utils.engine_group import ServerGroup
        from slime.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig

        class FakeRemoteMethod:
            def __init__(self, value):
                self.value = value

            def remote(self):
                return self.value

        class FakeEngine:
            def __init__(self, url_ref):
                self.get_url = FakeRemoteMethod(url_ref)

        def fake_start_router(args, *, has_pd_disaggregation=False, force_new=False):
            assert has_pd_disaggregation is False
            assert force_new is False
            return "127.0.0.1", 3456

        def fake_resolve_sglang_config(args):
            return SglangConfig(
                models=[
                    ModelConfig(
                        name="default",
                        server_groups=[
                            ServerGroupConfig(worker_type="encoder", num_gpus=1),
                            ServerGroupConfig(worker_type="regular", num_gpus=1),
                        ],
                    )
                ]
            )

        def fake_start_engines(self, port_cursors=None):
            if self.worker_type == "encoder":
                self.all_engines = [FakeEngine("encoder-url-ref") for _ in self.all_engines]
            else:
                self.all_engines = [object() for _ in self.all_engines]
            return [f"{self.worker_type}-init-{self.rank_offset}"], port_cursors or {}

        ray_get_calls = []

        def fake_ray_get(refs):
            ray_get_calls.append(refs)
            if refs == ["encoder-url-ref"]:
                return ["http://encoder"]
            return None

        monkeypatch.setattr(deployment, "_start_router", fake_start_router)
        monkeypatch.setattr(deployment, "resolve_sglang_config", fake_resolve_sglang_config)
        monkeypatch.setattr(ServerGroup, "start_engines", fake_start_engines)
        monkeypatch.setattr(disaggregation.ray, "get", fake_ray_get)

        args = Namespace(
            rollout_external=False,
            rollout_num_gpus_per_engine=1,
            num_gpus_per_node=8,
            debug_train_only=False,
            debug_rollout_only=False,
            colocate=False,
            actor_num_nodes=1,
            actor_num_gpus_per_node=8,
            offload_rollout=False,
            hf_checkpoint="/tmp/hf",
        )

        servers, init_handles = deployment.start_rollout_servers(args, pg=(None, [], []))

        groups = servers["default"].server_groups
        assert [group.worker_type for group in groups] == ["encoder", "regular"]
        assert groups[1].sglang_overrides["language_only"] is True
        assert groups[1].sglang_overrides["encoder_urls"] == ["http://encoder"]
        assert init_handles == ["regular-init-1"]
        assert ray_get_calls == [["encoder-init-0"], ["encoder-url-ref"]]


def _start_colocated_epd(monkeypatch, group_configs):
    from slime.backends.sglang_utils import disaggregation
    from slime.backends.sglang_utils.engine_group import ServerGroup, ServerGroupPlacement
    from slime.backends.sglang_utils.sglang_config import ModelConfig

    args = Namespace(
        colocate=True,
        offload_rollout=True,
        num_gpus_per_node=8,
        rollout_num_gpus_per_engine=2,
        hf_checkpoint="/tmp/hf",
    )
    model = ModelConfig(name="actor", server_groups=group_configs)
    model.resolve(args)
    placement = ServerGroupPlacement(args=args, pg=None, rollout_pg_offset=0, megatron_num_gpus=4)
    events = []
    overrides_at_start = {}

    def start_engines(group, port_cursors):
        events.append(group.worker_type)
        overrides_at_start[group.worker_type] = group.sglang_overrides.copy()
        if group.worker_type == "encoder":
            engine = Mock()
            engine.get_url.remote.return_value = "encoder-url"
            group.all_engines = [engine]
        handles = [f"{group.worker_type}-init"] if group.all_engines else []
        return handles, port_cursors

    def ray_get(refs):
        events.extend(refs)
        if refs == ["encoder-url"]:
            return ["http://encoder"]

    monkeypatch.setattr(ServerGroup, "start_engines", start_engines)
    monkeypatch.setattr(disaggregation.ray, "get", ray_get)
    groups, handles, _ = disaggregation.start_epd_server_groups(model, placement, "127.0.0.1", 3456, {})

    non_encoders = [g.worker_type for g in group_configs if g.worker_type != "encoder"]
    assert events == ["encoder", "encoder-init", "encoder-url", *non_encoders]
    assert handles == [f"{kind}-init" for kind in non_encoders if kind != "placeholder"]
    return groups, overrides_at_start


def test_epd_preserves_placeholder_placement(monkeypatch):
    from slime.backends.sglang_utils.sglang_config import ServerGroupConfig

    groups, started = _start_colocated_epd(
        monkeypatch,
        [
            ServerGroupConfig(worker_type="placeholder", num_gpus=4),
            ServerGroupConfig(worker_type="encoder", num_gpus=2),
            ServerGroupConfig(worker_type="prefill", num_gpus=2),
            ServerGroupConfig(worker_type="decode", num_gpus=2),
        ],
    )

    assert [(g.worker_type, g.gpu_offset, g.rank_offset, g.needs_offload) for g in groups] == [
        ("placeholder", 0, 0, True),
        ("encoder", 4, 2, False),
        ("prefill", 6, 3, False),
        ("decode", 8, 4, False),
    ]
    assert "enable_memory_saver" not in started["placeholder"]
    for kind in ("encoder", "prefill", "decode"):
        assert started[kind]["enable_memory_saver"] is False
    assert started["prefill"]["language_only"] is True
    assert started["prefill"]["encoder_urls"] == ["http://encoder"]
    for kind in ("placeholder", "encoder", "decode"):
        assert "language_only" not in started[kind]
        assert "encoder_urls" not in started[kind]


@pytest.mark.parametrize("worker_type", ["prefill", "regular"])
@pytest.mark.parametrize("overrides", [{}, {"language_only": False}, {"encoder_urls": ["http://custom"]}])
def test_epd_places_llm_before_encoder_and_preserves_overrides(monkeypatch, worker_type, overrides):
    from slime.backends.sglang_utils.sglang_config import ServerGroupConfig

    llm = ServerGroupConfig(worker_type=worker_type, num_gpus=4, overrides=overrides.copy())
    encoder = ServerGroupConfig(worker_type="encoder", num_gpus=2)
    groups, started = _start_colocated_epd(monkeypatch, [llm, encoder])

    assert [(g.worker_type, g.gpu_offset, g.rank_offset, g.needs_offload) for g in groups] == [
        (worker_type, 0, 0, True),
        ("encoder", 4, 2, False),
    ]
    assert started[worker_type]["language_only"] is overrides.get("language_only", True)
    assert started[worker_type]["encoder_urls"] == overrides.get("encoder_urls", ["http://encoder"])
    assert llm.overrides == {"model_path": "/tmp/hf", **overrides}


@pytest.mark.parametrize("first_model", ["regular", "pd", "epd"])
@pytest.mark.parametrize("second_model", ["regular", "pd", "epd"])
def test_models_starting_concurrently_use_disjoint_ports(monkeypatch, first_model, second_model):
    from slime.backends.sglang_utils import deployment, engine_group
    from slime.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig, SglangConfig

    layouts = {
        "regular": [("regular", 4)],
        "pd": [("prefill", 2), ("decode", 2)],
        "epd": [("encoder", 1), ("prefill", 1), ("decode", 2)],
    }
    config = SglangConfig(
        models=[
            ModelConfig(
                name=name,
                update_weights=(name == "actor"),
                server_groups=[
                    ServerGroupConfig(worker_type=worker_type, num_gpus=num_gpus)
                    for worker_type, num_gpus in layouts[layout]
                ],
            )
            for name, layout in (("actor", first_model), ("ref", second_model))
        ]
    )
    engines = []

    def create_engine(*args, **kwargs):
        engine = Mock()
        # Simulate slow initialization: ports are still free when the next
        # model is allocated. OS availability checks cannot prevent reuse.
        engine._get_current_node_ip_and_free_port.remote.side_effect = lambda start_port=10000, consecutive=1: (
            "127.0.0.1",
            start_port,
        )
        engine.get_url.remote.side_effect = lambda: f"http://127.0.0.1:{engine.init.remote.call_args.kwargs['port']}"
        engines.append(engine)
        return engine

    actor = Mock()
    actor.options.return_value.remote.side_effect = create_engine
    monkeypatch.setattr(engine_group.ray, "remote", lambda cls: actor)
    monkeypatch.setattr(engine_group.ray, "get", lambda refs: refs)
    monkeypatch.setattr(engine_group, "PlacementGroupSchedulingStrategy", lambda **kwargs: None)
    monkeypatch.setattr(deployment, "resolve_sglang_config", lambda args: config)
    monkeypatch.setattr(
        deployment, "_start_router", lambda args, **kwargs: ("127.0.0.1", 3456 + int(kwargs["force_new"]))
    )
    args = Namespace(
        rollout_external=False,
        rollout_num_gpus=8,
        rollout_num_gpus_per_engine=1,
        num_gpus_per_node=8,
        sglang_dp_size=1,
        debug_train_only=False,
        debug_rollout_only=False,
        colocate=True,
        actor_num_nodes=1,
        actor_num_gpus_per_node=8,
        offload_rollout=True,
        hf_checkpoint="/tmp/hf",
    )

    servers, init_handles = deployment.start_rollout_servers(args, pg=(None, list(range(8)), list(range(8))))

    assert list(servers) == ["actor", "ref"]
    assert len(engines) == 8
    assert len(init_handles) == 8 - (first_model == "epd") - (second_model == "epd")
    reserved = set()
    for engine in engines:
        ports = engine.init.remote.call_args.kwargs
        dist_port = int(ports["dist_init_addr"].rsplit(":", 1)[1])
        requested = [ports["port"], ports["nccl_port"], *range(dist_port, dist_port + 30 + args.sglang_dp_size)]
        if "disaggregation_bootstrap_port" in ports:
            requested.append(ports["disaggregation_bootstrap_port"])
        assert len(requested) == len(set(requested))
        assert reserved.isdisjoint(requested), f"Reused ports: {reserved.intersection(requested)}"
        reserved.update(requested)


class TestGetModelUrl:
    def test_get_model_url_basic(self):
        """get_model_url should return the correct URL for a named model."""
        from argparse import Namespace

        from slime.rollout.sglang_rollout import get_model_url

        args = Namespace(
            sglang_router_ip="10.0.0.1",
            sglang_router_port=3000,
            sglang_model_routers={
                "actor": ("10.0.0.1", 3000),
                "ref": ("10.0.0.1", 3001),
            },
        )
        assert get_model_url(args, "actor") == "http://10.0.0.1:3000/generate"
        assert get_model_url(args, "ref") == "http://10.0.0.1:3001/generate"
        assert get_model_url(args, "ref", "/v1/chat/completions") == "http://10.0.0.1:3001/v1/chat/completions"

    def test_get_model_url_fallback(self):
        """get_model_url should fall back to default router if model not found."""
        from argparse import Namespace

        from slime.rollout.sglang_rollout import get_model_url

        args = Namespace(
            sglang_router_ip="10.0.0.1",
            sglang_router_port=3000,
            sglang_model_routers={"actor": ("10.0.0.1", 3000)},
        )
        assert get_model_url(args, "unknown") == "http://10.0.0.1:3000/generate"

    def test_get_model_url_no_routers(self):
        """get_model_url should work when sglang_model_routers is not set."""
        from argparse import Namespace

        from slime.rollout.sglang_rollout import get_model_url

        args = Namespace(
            sglang_router_ip="10.0.0.1",
            sglang_router_port=3000,
        )
        assert get_model_url(args, "anything") == "http://10.0.0.1:3000/generate"


@pytest.mark.parametrize(
    "rpc_range",
    [
        {},
        {"MC_MIN_RPC_PORT": "31000", "MC_MAX_RPC_PORT": "32000"},
        {"MC_MIN_PRC_PORT": "31000", "MC_MAX_PRC_PORT": "32000"},
        {"MC_MIN_RPC_PORT": "16000"},
        {"MC_MAX_PRC_PORT": "25000"},
    ],
)
def test_encoder_launch_preserves_legacy_process_helper(monkeypatch, rpc_range):
    from slime.backends.sglang_utils import sglang_engine

    monkeypatch.setattr(sglang_engine.os, "environ", rpc_range.copy())
    calls = []
    process = object()
    module = ModuleType("sglang.srt.disaggregation.encode_server")

    def launch(server_args, **kwargs):
        calls.append((server_args, kwargs))
        return process

    module.launch_server_process = launch
    monkeypatch.setitem(sys.modules, module.__name__, module)
    args = Namespace(encoder_only=True)
    assert sglang_engine.launch_server_process(args) is process
    assert calls == [(args, {"start_method": "spawn", "wait_for_server": True})]
    assert dict(sglang_engine.os.environ) == (rpc_range or {"MC_MIN_PRC_PORT": "27000", "MC_MAX_PRC_PORT": "28000"})


@pytest.mark.parametrize("encoder_only", [False, True])
def test_spawned_server_selects_current_entrypoint(monkeypatch, encoder_only):
    import sglang.srt.utils

    from slime.backends.sglang_utils import sglang_engine

    calls = []
    module_name = (
        "sglang.srt.disaggregation.encoder.http_server" if encoder_only else "sglang.srt.entrypoints.http_server"
    )
    module = ModuleType(module_name)
    module.launch_server = lambda args: calls.append(args)
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(sglang.srt.utils, "kill_itself_when_parent_died", lambda: None)
    monkeypatch.setattr(sglang_engine, "_prepare_server_stdin", lambda: None)
    monkeypatch.setattr(sglang_engine.os, "getppid", lambda: 123)
    args = Namespace(encoder_only=encoder_only)
    sglang_engine._launch_server(args, parent_pid=123)
    assert calls == [args]
    sglang_engine._launch_server(args, parent_pid=456)
    assert calls == [args]


@pytest.mark.parametrize("node_rank", [0, 1])
def test_isolated_server_launch_waits_for_node_zero_before_registering(monkeypatch, node_rank):
    from slime.backends.sglang_utils import sglang_engine

    executable = "/path with spaces/serve-python.sh"
    engine = sglang_engine.SGLangEngine(Namespace(sglang_python_executable=executable), rank=node_rank)
    engine.node_rank = node_rank
    engine.server_host = "[::1]"
    engine.server_port = 15000
    engine._register_to_router = Mock()
    process = Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    health = Mock()
    monkeypatch.setattr(sglang_engine, "launch_server_subprocess", launch)
    monkeypatch.setattr(sglang_engine, "_wait_server_healthy", health)
    monkeypatch.setattr(sglang_engine, "sglang_model_config_overrides", lambda path, overrides: overrides)
    # The control environment must not construct a serving-side ServerArgs.
    monkeypatch.setattr(sglang_engine, "ServerArgs", Mock(side_effect=AssertionError("wrong Python environment")))
    args = {"model_path": "/checkpoint", "api_key": "secret"}
    engine._init_normal(args)
    launch.assert_called_once_with(executable, args)
    if node_rank == 0:
        assert health.call_args.kwargs["base_url"] == "http://[::1]:15000"
        assert health.call_args.kwargs["api_key"] == "secret"
        assert health.call_args.kwargs["is_process_alive"]()
        process.poll.return_value = 1
        assert not health.call_args.kwargs["is_process_alive"]()
    else:
        health.assert_not_called()
    engine._register_to_router.assert_called_once_with(args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
