"""Unit tests for Megatron role config parsing and application."""

import sys
import tempfile
import types
from argparse import Namespace

import pytest
import yaml

NUM_GPUS = 0


@pytest.fixture(autouse=True)
def _stub_sglang_argument_dependencies(monkeypatch):
    """Keep role-config parsing independent of the SGLang runtime package."""
    sglang = types.ModuleType("sglang")
    sglang.__path__ = []
    sglang_srt = types.ModuleType("sglang.srt")
    sglang_srt.__path__ = []
    server_args = types.ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = type("ServerArgs", (), {})

    sglang_router = types.ModuleType("sglang_router")
    sglang_router.__path__ = []
    launch_router = types.ModuleType("sglang_router.launch_router")
    launch_router.RouterArgs = type("RouterArgs", (), {})

    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", sglang_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args)
    monkeypatch.setitem(sys.modules, "sglang_router", sglang_router)
    monkeypatch.setitem(sys.modules, "sglang_router.launch_router", launch_router)


def _write_yaml(data: dict) -> str:
    handle = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.dump(data, handle)
    handle.flush()
    return handle.name


def _base_args(**overrides):
    args = dict(
        lr=2e-6,
        tensor_model_parallel_size=1,
        kl_coef=0.1,
        use_kl_loss=False,
        use_opd=True,
        opd_type="megatron",
        custom_advantage_function_path="slime.test.adv",
        untie_embeddings_and_output_weights=False,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
        critic_num_nodes=1,
        critic_num_gpus_per_node=1,
        use_critic=False,
        megatron_config_path=None,
        start_rollout_id=None,
    )
    args.update(overrides)
    return Namespace(**args)


class TestMegatronRoleConfig:
    def test_parse_actor_and_critic_role_overrides(self):
        from slime.utils.arguments import parse_megatron_role_args

        path = _write_yaml(
            {
                "megatron": [
                    {
                        "name": "default",
                        "role": "critic",
                        "overrides": {"lr": "1e-5", "tensor_model_parallel_size": 2},
                    },
                    {"name": "default", "role": "actor", "overrides": {"lr": "1e-6", "tensor_model_parallel_size": 4}},
                ]
            }
        )
        args = _base_args()

        actor_args = parse_megatron_role_args(args, path, role="actor")
        critic_args = parse_megatron_role_args(args, path, role="critic")

        assert actor_args.lr == 1e-6
        assert actor_args.tensor_model_parallel_size == 4
        assert actor_args.kl_coef == args.kl_coef
        assert actor_args.use_opd is args.use_opd

        assert critic_args.lr == 1e-5
        assert critic_args.tensor_model_parallel_size == 2
        assert critic_args.kl_coef == 0
        assert critic_args.use_opd is False
        assert critic_args.custom_advantage_function_path is None
        assert critic_args.untie_embeddings_and_output_weights is True

    def test_missing_role_inherits_base_args(self):
        from slime.utils.arguments import parse_megatron_role_args

        path = _write_yaml(
            {
                "megatron": [
                    {"name": "default", "role": "actor", "overrides": {"lr": "1e-6"}},
                ]
            }
        )
        args = _base_args()

        critic_args = parse_megatron_role_args(args, path, role="critic")

        assert critic_args is not args
        assert critic_args.lr == args.lr
        assert critic_args.kl_coef == 0
        assert critic_args.use_opd is False

    @pytest.mark.parametrize(
        "config",
        [
            {"critic": [{"name": "default", "overrides": {"lr": "1e-5"}}]},
            {"lr": "1e-5"},
            {},
        ],
    )
    def test_requires_top_level_megatron_key(self, config):
        from slime.utils.arguments import parse_megatron_role_args

        path = _write_yaml(config)
        args = _base_args()

        with pytest.raises(AssertionError, match="top-level 'megatron' list"):
            parse_megatron_role_args(args, path, role="critic")

    def test_create_training_models_applies_critic_defaults_without_yaml(self, monkeypatch):
        from slime.observability.wandb_utils import _compute_config_for_logging
        from slime.ray import placement_group

        args = _base_args(use_critic=True, num_rollout=1, start_rollout_id=0, disable_param_buffers_cpu_backup=True)
        original = vars(args).copy()
        logged = _compute_config_for_logging(args)

        def fake_allocate_train_group(args, **kwargs):
            return types.SimpleNamespace(args=args, create=lambda rollout_manager: [0])

        monkeypatch.setattr(placement_group, "allocate_train_group", fake_allocate_train_group)
        monkeypatch.setattr(placement_group.ray, "get", lambda value: value)
        manager = types.SimpleNamespace(load=types.SimpleNamespace(remote=lambda rollout_id: None))
        actor, critic = placement_group.create_training_models(args, {"actor": None, "critic": None}, manager)

        assert critic.args.kl_coef == 0
        assert critic.args.use_opd is False
        assert critic.args.custom_advantage_function_path is None
        assert critic.args.untie_embeddings_and_output_weights is True
        assert critic.args.disable_param_buffers_cpu_backup is False
        assert vars(actor.args) == original
        assert logged["critic/kl_coef"] == critic.args.kl_coef

    def test_create_training_models_applies_actor_override_without_critic(self, monkeypatch):
        from slime.ray import placement_group as placement_group_module

        path = _write_yaml(
            {
                "megatron": [
                    {"name": "default", "role": "actor", "overrides": {"lr": "1e-6"}},
                ]
            }
        )
        args = _base_args(megatron_config_path=path, use_critic=False)

        class DummyModel:
            def __init__(self, model_args, with_ref=False, with_opd_teacher=False):
                self.args = model_args
                self.with_ref = with_ref
                self.with_opd_teacher = with_opd_teacher
                self.create_calls = []
                self.rollout_manager = None

            def create(self, rollout_manager=None):
                self.rollout_manager = rollout_manager
                self.create_calls.append(
                    {
                        "args": self.args,
                        "with_ref": self.with_ref,
                        "with_opd_teacher": self.with_opd_teacher,
                        "rollout_manager": rollout_manager,
                    }
                )
                return [7]

        def fake_allocate_train_group(
            args,
            num_nodes,
            num_gpus_per_node,
            pg,
            role="actor",
            with_ref=False,
            with_opd_teacher=False,
        ):
            return DummyModel(args, with_ref=with_ref, with_opd_teacher=with_opd_teacher)

        monkeypatch.setattr(placement_group_module, "allocate_train_group", fake_allocate_train_group)
        monkeypatch.setattr(placement_group_module.ray, "get", lambda value: value)

        loaded_rollout_ids = []
        rollout_manager = types.SimpleNamespace(load=types.SimpleNamespace(remote=loaded_rollout_ids.append))
        actor_model, critic_model = placement_group_module.create_training_models(
            args,
            {"actor": None, "critic": None},
            rollout_manager,
        )

        assert critic_model is None
        assert actor_model.args.lr == 1e-6
        assert actor_model.create_calls[0]["args"].lr == 1e-6
        assert args.start_rollout_id == 7
        assert loaded_rollout_ids == [6]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
