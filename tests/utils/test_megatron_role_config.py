"""Unit tests for Megatron role config parsing and application."""

import sys
import tempfile
import types
from argparse import Namespace
from pathlib import Path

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


def _write_checkpoint(path, step, content):
    model = Path(path) / (step if step == "release" else f"iter_{step:07d}") / "model"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(content)
    (Path(path) / "latest_checkpointed_iteration.txt").write_text(str(step))


class _FakeTrainGroup:
    """Save and load like Megatron: ``<save>/iter_<rollout_id>`` plus a tracker file."""

    def __init__(self, args, role="actor", **kwargs):
        self.args, self.role, self.loaded = args, role, None

    def create(self, rollout_manager):
        tracker = Path(self.args.load) / "latest_checkpointed_iteration.txt"
        if not tracker.exists():
            return [1]
        step = tracker.read_text() if self.args.ckpt_step is None else self.args.ckpt_step
        directory = step if step == "release" else f"iter_{int(step):07d}"
        self.loaded = (Path(self.args.load) / directory / "model").read_text()
        return [1 if step == "release" or self.args.finetune else int(step) + 1]

    def save_model(self, rollout_id, force_sync=False):
        _write_checkpoint(self.args.save, rollout_id, f"{self.role} {rollout_id}")


def _create_fake_ppo_models(monkeypatch, **overrides):
    from slime.ray import placement_group

    monkeypatch.setattr(placement_group, "allocate_train_group", lambda **kwargs: _FakeTrainGroup(**kwargs))
    monkeypatch.setattr(placement_group.ray, "get", lambda value: value)
    remote = types.SimpleNamespace(remote=lambda *args: None)
    rollout_manager = types.SimpleNamespace(load=remote, save=remote)
    values = dict(load="ckpt", save="ckpt", ckpt_step=None, finetune=False, use_critic=True, num_rollout=10)
    values.update(rollout_data_transport="object-store", release_train=False)
    args = _base_args(**{**values, **overrides})
    actor, critic = placement_group.create_training_models(args, {"actor": None, "critic": None}, rollout_manager)
    return args, actor, critic, rollout_manager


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

    @pytest.mark.parametrize(
        ("critic_overrides", "critic_dir"),
        [
            pytest.param(None, "ckpt/critic", id="no_yaml"),
            pytest.param({"lr": 1e-5, "save": "ckpt/"}, "ckpt/critic", id="yaml_with_same_save_path"),
            pytest.param({"save": "own", "load": "own"}, "own", id="yaml_with_own_paths"),
        ],
    )
    def test_actor_and_critic_resume_from_their_own_checkpoint(
        self, tmp_path, monkeypatch, critic_overrides, critic_dir
    ):
        from slime.data.checkpoint import save_checkpoint

        monkeypatch.chdir(tmp_path)
        config = None
        if critic_overrides is not None:
            config = _write_yaml({"megatron": [{"role": "critic", "overrides": critic_overrides}]})

        args, actor, critic, rollout_manager = _create_fake_ppo_models(monkeypatch, megatron_config_path=config)
        assert (actor.loaded, critic.loaded) == (None, None)
        save_checkpoint(args, 3, actor, critic, rollout_manager, actor_trains=True)

        args, actor, critic, _ = _create_fake_ppo_models(monkeypatch, megatron_config_path=config)
        assert (actor.loaded, critic.loaded) == ("actor 3", "critic 3")
        assert (actor.args.save, critic.args.save) == ("ckpt", critic_dir)
        assert args.start_rollout_id == 4

    @pytest.mark.parametrize("critic_overrides", [{}, {"load": "trained"}], ids=["interrupted_save", "own_load"])
    def test_resume_rejects_actor_and_critic_at_different_steps(self, tmp_path, monkeypatch, critic_overrides):
        monkeypatch.chdir(tmp_path)
        config = _write_yaml({"megatron": [{"role": "critic", "overrides": critic_overrides}]})
        for step in (3, 5):
            _write_checkpoint("ckpt", step, f"actor {step}")
        _write_checkpoint("ckpt/critic", 3, "critic 3")
        _write_checkpoint("trained", 9, "critic 9")

        critic_start = 10 if critic_overrides else 4
        with pytest.raises(ValueError, match=f"actor would resume at rollout 6, the critic at {critic_start}"):
            _create_fake_ppo_models(monkeypatch, megatron_config_path=config)

        if not critic_overrides:
            args, actor, critic, _ = _create_fake_ppo_models(monkeypatch, megatron_config_path=config, ckpt_step=3)
            assert (actor.loaded, critic.loaded) == ("actor 3", "critic 3")
            assert args.start_rollout_id == 4

    @pytest.mark.parametrize(
        ("overrides", "start_rollout_id"),
        [
            pytest.param({"load": "base"}, 10, id="initial_actor_with_trained_critic"),
            pytest.param({"finetune": True}, 1, id="finetune_from_interrupted_run"),
            pytest.param({"start_rollout_id": 6}, 6, id="given_start_rollout_id"),
        ],
    )
    def test_start_from_different_steps(self, tmp_path, monkeypatch, overrides, start_rollout_id):
        monkeypatch.chdir(tmp_path)
        config = _write_yaml({"megatron": [{"role": "critic", "overrides": {"load": "trained"}}]})
        _write_checkpoint("base", "release", "base")
        _write_checkpoint("ckpt", 5, "actor 5")
        _write_checkpoint("trained", 9, "critic 9")

        args, _, critic, _ = _create_fake_ppo_models(monkeypatch, megatron_config_path=config, **overrides)
        assert critic.loaded == "critic 9"
        assert args.start_rollout_id == start_rollout_id


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
