"""On HIP, the ROCm checkpoint writer patch goes where Megatron's async save takes its writer from, or is skipped."""

import ast
import importlib
import sys
import types
from pathlib import Path

import pytest

NUM_GPUS = 0

REPO = Path(__file__).resolve().parents[1]
STRATEGIES = "megatron.core.dist_checkpointing.strategies"
FILESYSTEM_ASYNC = f"{STRATEGIES}.filesystem_async"
NVRX_ASYNC_CKPT = "nvidia_resiliency_ext.checkpointing.async_ckpt"
NVRX_FILESYSTEM_ASYNC = f"{NVRX_ASYNC_CKPT}.filesystem_async"


class _ReachedNextStep(Exception):
    """Raised by the first call after the HIP block."""


def _stop(*args, **kwargs):
    """Stand in for the call after the HIP block."""
    raise _ReachedNextStep


def _hip_function(relative_path, name, next_call):
    """Compile one top-level function with torch reporting HIP and the call after the HIP block stubbed out."""
    path = REPO / relative_path
    definition = next(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    namespace = {"torch": types.SimpleNamespace(version=types.SimpleNamespace(hip="6.4", cuda=None)), next_call: _stop}
    for annotation in ("Namespace", "DDP", "MegatronOptimizer", "OptimizerParamScheduler"):
        namespace[annotation] = type(annotation, (), {})
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class _Writer:
    """FileSystemWriterAsync of Megatron or nvidia_resiliency_ext, as far as the ROCm writer subclasses it."""

    @staticmethod
    def preload_tensors(*args, **kwargs):
        return args, kwargs


def _packages(monkeypatch, names):
    """Register empty packages, so that below them only the modules a test adds can be imported."""
    for name in names:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)


def _writer_layout(monkeypatch, layout):
    """Provide Megatron's own filesystem_async, nvidia_resiliency_ext's, or neither; return the module provided."""
    _packages(monkeypatch, ("megatron", "megatron.core", "megatron.core.dist_checkpointing", STRATEGIES))
    monkeypatch.delitem(sys.modules, FILESYSTEM_ASYNC, raising=False)
    # None blocks an installed nvidia_resiliency_ext unless the layout provides one.
    monkeypatch.setitem(sys.modules, "nvidia_resiliency_ext", None)
    monkeypatch.delitem(sys.modules, "slime.utils.rocm_checkpoint_writer", raising=False)
    name = {"megatron": FILESYSTEM_ASYNC, "nvidia_resiliency_ext": NVRX_FILESYSTEM_ASYNC}.get(layout)
    if name is None:
        return None
    if layout == "nvidia_resiliency_ext":
        _packages(monkeypatch, ("nvidia_resiliency_ext", "nvidia_resiliency_ext.checkpointing", NVRX_ASYNC_CKPT))
    writer_module = types.ModuleType(name)
    writer_module.FileSystemWriterAsync = type("FileSystemWriterAsync", (_Writer,), {})
    monkeypatch.setitem(sys.modules, name, writer_module)
    return writer_module


@pytest.mark.parametrize(
    "relative_path, name, next_call, call_args",
    [
        (
            "slime/backends/megatron_utils/model.py",
            "initialize_model_and_optimizer",
            "setup_model_and_optimizer",
            (None,),
        ),
        ("tools/convert_hf_to_torch_dist.py", "main", "configure_logger", ()),
    ],
)
@pytest.mark.parametrize("layout", ["megatron", "nvidia_resiliency_ext", "neither"])
def test_hip_writer_patch_follows_the_writer_layout(
    monkeypatch, capsys, relative_path, name, next_call, call_args, layout
):
    writer_module = _writer_layout(monkeypatch, layout)
    base = writer_module.FileSystemWriterAsync if writer_module else None
    function = _hip_function(relative_path, name, next_call)

    with pytest.raises(_ReachedNextStep):
        function(*call_args)

    printed = capsys.readouterr().out
    if writer_module is None:
        assert "FileSystemWriterAsync patch skipped" in printed
        return
    from slime.utils.rocm_checkpoint_writer import ROCmFileSystemWriterAsync

    assert writer_module.FileSystemWriterAsync is ROCmFileSystemWriterAsync
    assert issubclass(ROCmFileSystemWriterAsync, base)
    assert f"Applied FileSystemWriterAsync patch for HIP compatibility in {writer_module.__name__}" in printed


def test_rocm_writer_turns_off_non_blocking_in_the_nvidia_resiliency_ext_call(monkeypatch):
    # nvidia_resiliency_ext 0.7.0 builds partial(self.preload_tensors, (checkpoint_dir, data), True).
    _writer_layout(monkeypatch, "nvidia_resiliency_ext")
    rocm_checkpoint_writer = importlib.import_module("slime.utils.rocm_checkpoint_writer")
    hip_torch = types.SimpleNamespace(version=types.SimpleNamespace(hip="6.4"))
    monkeypatch.setattr(rocm_checkpoint_writer, "torch", hip_torch)

    args, kwargs = rocm_checkpoint_writer.ROCmFileSystemWriterAsync.preload_tensors(("ckpt", "data"), True)

    assert args == (("ckpt", "data"), False)
    assert kwargs == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
