"""slime's checkpoint loads follow the per-load policy in ``args`` on Megatron ae76c60e6 and on core 0.22.

Megatron core 0.22 (NVIDIA/Megatron-LM#8558) reads load_dir / finetune / load_optim / load_rng / ckpt_step from the run
config frozen at init unless they are passed as keywords; slime swaps them in ``args`` for the reference model, the OPD
teacher and disk weight updates. CPU-only: Megatron's ``load_checkpoint`` is replaced by stubs with the signatures of
both versions.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

NUM_GPUS = 0

ROOT = Path(__file__).resolve().parents[1]


def load_ae76c60e(
    ddp_model,
    optimizer,
    opt_param_scheduler,
    load_arg="load",
    strict=True,
    checkpointing_context=None,
    skip_load_to_model_and_opt=False,
    *,
    restore_training_state=False
):
    raise AssertionError("replaced per test")


_UNSET = object()  # Megatron core 0.22's "omitted" default


def load_core_022(
    ddp_model,
    optimizer,
    opt_param_scheduler,
    strict=True,
    checkpointing_context=None,
    skip_load_to_model_and_opt=False,
    *,
    restore_training_state=False,
    record_finetune=False,
    load_dir=_UNSET,
    finetune=None,
    load_optim=None,
    load_rng=None,
    ckpt_format=None,
    ckpt_step=_UNSET,
    pretrained_checkpoint=_UNSET,
    non_persistent_ckpt_type=_UNSET
):
    raise AssertionError("replaced per test")


def load_checkpoint_module(monkeypatch, megatron_load, args):
    calls = []

    def recording_load(*a, **kwargs):
        calls.append(kwargs)
        # the iteration Megatron reports: the selected step, else the tracker's (3)
        return (kwargs["ckpt_step"] if kwargs.get("ckpt_step") is not None else 3), 0

    recording_load.__signature__ = __import__("inspect").signature(megatron_load)
    modules = {
        "megatron.training.checkpointing": {"load_checkpoint": recording_load, "save_checkpoint": None},
        "megatron.training.global_vars": {"get_args": lambda: args},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "torch.distributed._shard.sharding_spec", None)
    path = ROOT / "slime/backends/megatron_utils/checkpoint.py"
    spec = importlib.util.spec_from_file_location("checkpoint_load_policy_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls


def checkpoint_args(tmp_path, name, **overrides):
    directory = tmp_path / name
    directory.mkdir(exist_ok=True)
    (directory / "latest_checkpointed_iteration.txt").write_text("3")
    values = dict(
        load=str(directory),
        finetune=False,
        no_load_optim=False,
        no_load_rng=False,
        ckpt_step=None,
        use_stateless_adam=False,
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


@pytest.mark.parametrize("with_optimizer", [False, True])
def test_ae76c60e_load_gets_only_restore_training_state(monkeypatch, tmp_path, with_optimizer):
    args = checkpoint_args(tmp_path, "actor")
    module, calls = load_checkpoint_module(monkeypatch, load_ae76c60e, args)
    module.load_checkpoint(None, object() if with_optimizer else None, None, checkpointing_context={})
    [kwargs] = calls
    assert kwargs["restore_training_state"] is with_optimizer
    assert not {"load_dir", "finetune", "load_optim", "load_rng", "ckpt_step"} & kwargs.keys()


def test_core_022_load_follows_args_swapped_for_reference_model(monkeypatch, tmp_path):
    # The actor resumed from its own checkpoint at --ckpt-step 2; load_other_checkpoint then swaps args for the
    # reference model. Megatron core 0.22 would otherwise use the run config's (the actor's) values.
    args = checkpoint_args(tmp_path, "actor", ckpt_step=2)
    module, calls = load_checkpoint_module(monkeypatch, load_core_022, args)
    module.load_checkpoint(None, object(), None, checkpointing_context={})
    args.load = checkpoint_args(tmp_path, "ref").load
    args.no_load_optim = args.no_load_rng = args.finetune = True
    args.ckpt_step = None
    module.load_checkpoint(None, None, None, checkpointing_context={})
    actor, reference = calls
    assert actor == dict(
        actor,
        restore_training_state=True,
        load_dir=str(tmp_path / "actor"),
        finetune=False,
        load_optim=True,
        load_rng=True,
        ckpt_step=2,
    )
    assert reference == dict(
        reference,
        restore_training_state=False,
        load_dir=str(tmp_path / "ref"),
        finetune=True,
        load_optim=False,
        load_rng=False,
        ckpt_step=None,
    )


def test_core_022_stateless_adam_skips_optimizer_state(monkeypatch, tmp_path):
    args = checkpoint_args(tmp_path, "actor", use_stateless_adam=True)
    module, calls = load_checkpoint_module(monkeypatch, load_core_022, args)
    module.load_checkpoint(None, None, None, checkpointing_context={})
    assert calls[0]["load_optim"] is False
