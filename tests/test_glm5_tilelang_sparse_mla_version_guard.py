import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

NUM_GPUS = 0

_MISSING = object()


class _PassConfigKey:
    TL_DISABLE_TMA_LOWER = "disable_tma_lower"
    TL_DISABLE_WARP_SPECIALIZED = "disable_warp_specialized"
    TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE = "enable_aggressive_shared_memory_merge"


def _load_bwd(monkeypatch, version):
    def jit(**kwargs):
        # Expose each kernel's decorator arguments without compiling it.
        return lambda func: kwargs

    tilelang = ModuleType("tilelang")
    if version is not _MISSING:
        tilelang.__version__ = version
    tilelang.jit = jit
    tilelang.PassConfigKey = _PassConfigKey
    tilelang.language = SimpleNamespace(bfloat16="bfloat16", float32="float32", int32="int32")
    monkeypatch.setitem(sys.modules, "tilelang", tilelang)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))

    source = Path(__file__).parents[1] / "slime_plugins/models/glm5/ops/tilelang_sparse_mla_bwd.py"
    spec = importlib.util.spec_from_file_location("tilelang_sparse_mla_bwd", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.bwd


@pytest.mark.parametrize(
    "version,enabled",
    [
        ("0.1.8", True),
        ("0.1.8+cu128.git1234abcd", True),
        ("0.1.9.dev0", False),
        ("0.1.9", False),
        ("0.1.10", False),
        ("0.1.10.post1", False),
        ("0.1.10+cu128.git1234abcd", False),
        ("0.1.11.dev0", False),
        ("0.1.11rc1", False),
        ("0.1.11", True),
        ("0.1.11+cu130.git1234abcd", True),
        ("0.2.0", True),
        ("0.0.dev0", False),
        ("0.0.dev0+git1234abcd", False),
        (None, False),
        pytest.param(_MISSING, False, id="missing-version"),
        ("invalid", False),
    ],
)
def test_bwd_jit_config(monkeypatch, version, enabled):
    config = _load_bwd(monkeypatch, version)
    assert config["out_idx"] == [-2]
    assert config["pass_configs"] == {
        _PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        _PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        _PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: enabled,
    }


def test_bwd_without_packaging(monkeypatch):
    monkeypatch.setitem(sys.modules, "packaging.version", None)
    config = _load_bwd(monkeypatch, "0.1.11")
    assert config["pass_configs"][_PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
