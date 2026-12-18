"""CPU checks for L3 HiCache storage backend clearing in SGLangEngine.flush_cache()."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import requests

NUM_GPUS = 0


@pytest.fixture
def engine_module(monkeypatch):
    server_args = types.ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = object
    utils = types.ModuleType("sglang.srt.utils")
    utils.kill_process_tree = lambda *_: None
    monkeypatch.setitem(sys.modules, server_args.__name__, server_args)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    path = Path(__file__).resolve().parents[1] / "slime/backends/sglang_utils/sglang_engine.py"
    spec = importlib.util.spec_from_file_location("hicache_flush_engine_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_response(status_code: int, text: str = ""):
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = text.encode("utf-8")
    return resp


def _init_normal_engine(engine_module, monkeypatch, server_args_dict):
    monkeypatch.setattr(engine_module, "sglang_model_config_overrides", lambda _m, o: o)
    monkeypatch.setattr(engine_module, "launch_server_process", lambda _sa: types.SimpleNamespace())
    monkeypatch.setattr(engine_module, "ServerArgs", lambda **kw: kw)
    engine = engine_module.SGLangEngine(types.SimpleNamespace(sglang_python_executable=None), rank=0)
    engine.node_rank = 0
    engine.server_host = "engine"
    engine.server_port = 30000
    engine.router_ip = None
    engine.router_port = None
    engine._init_normal({"model_path": "/model", **server_args_dict})
    return engine


def test_flush_cache_clears_l3_hicache_storage_backend_after_flush(engine_module, monkeypatch):
    engine = _init_normal_engine(
        engine_module,
        monkeypatch,
        {"enable_hierarchical_cache": True, "hicache_storage_backend": "file"},
    )
    calls = []

    def fake_get(url, **kwargs):
        calls.append(("GET", url))
        return _make_response(200, "Cache flushed.")

    def fake_post(url, **kwargs):
        calls.append(("POST", url))
        return _make_response(200, "Hierarchical cache storage backend cleared.")

    monkeypatch.setattr(engine_module.requests, "get", fake_get)
    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine.flush_cache()

    assert calls == [
        ("GET", "http://engine:30000/flush_cache"),
        ("POST", "http://engine:30000/hicache/storage-backend/clear"),
    ]


def test_flush_cache_falls_back_to_legacy_clear_route_on_404(engine_module, monkeypatch):
    engine = _init_normal_engine(
        engine_module,
        monkeypatch,
        {"enable_hierarchical_cache": True, "hicache_storage_backend": "mooncake"},
    )
    calls = []

    monkeypatch.setattr(engine_module.requests, "get", lambda url, **kw: _make_response(200))

    def fake_post(url, **kwargs):
        calls.append(url)
        if url.endswith("/hicache/storage-backend/clear"):
            return _make_response(404, "Not Found")
        return _make_response(200, "Cleared")

    monkeypatch.setattr(engine_module.requests, "post", fake_post)

    engine.flush_cache()

    assert calls == [
        "http://engine:30000/hicache/storage-backend/clear",
        "http://engine:30000/clear_hicache_storage",
    ]


def test_flush_cache_raises_when_hicache_storage_clear_fails(engine_module, monkeypatch):
    engine = _init_normal_engine(
        engine_module,
        monkeypatch,
        {"enable_hierarchical_cache": True, "hicache_storage_backend": "file"},
    )
    monkeypatch.setattr(engine_module.requests, "get", lambda url, **kw: _make_response(200))
    monkeypatch.setattr(
        engine_module.requests,
        "post",
        lambda url, **kw: _make_response(500, "storage backend unavailable"),
    )

    with pytest.raises(requests.HTTPError) as exc_info:
        engine.flush_cache()

    assert any("storage backend unavailable" in note for note in getattr(exc_info.value, "__notes__", []))


@pytest.mark.parametrize(
    "server_args_dict",
    [
        {},
        {"enable_hierarchical_cache": True, "hicache_storage_backend": None},
        {"enable_hierarchical_cache": False, "hicache_storage_backend": "file"},
    ],
)
def test_flush_cache_skips_storage_clear_without_active_l3_backend(engine_module, monkeypatch, server_args_dict):
    engine = _init_normal_engine(engine_module, monkeypatch, server_args_dict)
    get_calls = []

    def fake_get(url, **kwargs):
        get_calls.append(url)
        return _make_response(200)

    monkeypatch.setattr(engine_module.requests, "get", fake_get)
    monkeypatch.setattr(
        engine_module.requests,
        "post",
        lambda *a, **kw: pytest.fail("Should not call L3 storage clear when L3 HiCache is inactive"),
    )

    engine.flush_cache()

    assert get_calls == ["http://engine:30000/flush_cache"]


def test_external_engine_detects_l3_hicache_from_server_info(engine_module, monkeypatch):
    monkeypatch.setattr(
        engine_module,
        "get_server_info",
        lambda _url: {"enable_hierarchical_cache": True, "hicache_storage_backend": "file"},
    )
    engine = engine_module.SGLangEngine(types.SimpleNamespace(), rank=0)
    engine.node_rank = 0
    engine.server_host = "ext-engine"
    engine.server_port = 30001
    engine.router_ip = None
    engine.router_port = None
    engine._init_external({}, external_engine_need_check_fields=[])

    post_calls = []
    monkeypatch.setattr(engine_module.requests, "get", lambda url, **kw: _make_response(200))
    monkeypatch.setattr(
        engine_module.requests,
        "post",
        lambda url, **kw: (post_calls.append(url), _make_response(200))[1],
    )

    engine.flush_cache()

    assert post_calls == ["http://ext-engine:30001/hicache/storage-backend/clear"]


def test_nonzero_node_rank_skips_flush_and_hicache_clear(engine_module, monkeypatch):
    engine = engine_module.SGLangEngine(types.SimpleNamespace(), rank=1)
    engine.node_rank = 1
    engine._has_hicache_storage_backend = True
    monkeypatch.setattr(engine_module.requests, "get", lambda *a, **kw: pytest.fail("Only node rank 0 flushes"))
    monkeypatch.setattr(engine_module.requests, "post", lambda *a, **kw: pytest.fail("Only node rank 0 clears L3"))

    engine.flush_cache()
