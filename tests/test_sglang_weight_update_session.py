"""CPU checks for explicit SGLang weight-update sessions (begin/end_weight_update)."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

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
    spec = importlib.util.spec_from_file_location("weight_update_session_engine_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engine(engine_module, node_rank=0):
    engine = engine_module.SGLangEngine.__new__(engine_module.SGLangEngine)
    engine.node_rank = node_rank
    engine.server_host = "engine"
    engine.server_port = 30000
    return engine


def _response(engine_module, status_code, text=""):
    def raise_for_status():
        if status_code >= 400:
            raise engine_module.requests.exceptions.HTTPError(f"{status_code}")

    return types.SimpleNamespace(status_code=status_code, text=text, raise_for_status=raise_for_status)


@pytest.mark.parametrize("method", ["begin_weight_update", "end_weight_update"])
def test_session_request_posts_to_endpoint(engine_module, monkeypatch, method):
    calls = []

    def post(url, *, json):
        calls.append((url, json))
        return _response(engine_module, 200)

    monkeypatch.setattr(engine_module.requests, "post", post)
    assert getattr(_engine(engine_module), method)() is True
    assert calls == [(f"http://engine:30000/{method}", {})]


@pytest.mark.parametrize("method", ["begin_weight_update", "end_weight_update"])
def test_missing_session_endpoint_is_noop(engine_module, monkeypatch, method):
    # SGLang builds without session endpoints (e.g. slime's patched image) return 404.
    monkeypatch.setattr(engine_module.requests, "post", lambda url, *, json: _response(engine_module, 404))
    assert getattr(_engine(engine_module), method)() is False


def test_session_error_raises_with_response_text(engine_module, monkeypatch):
    monkeypatch.setattr(
        engine_module.requests,
        "post",
        lambda url, *, json: _response(engine_module, 400, "weight update session already active"),
    )
    with pytest.raises(engine_module.requests.exceptions.HTTPError) as exc_info:
        _engine(engine_module).begin_weight_update()
    assert any("already active" in note for note in exc_info.value.__notes__)


def test_nonzero_node_rank_sends_no_session_request(engine_module, monkeypatch):
    monkeypatch.setattr(
        engine_module.requests, "post", lambda *a, **kw: pytest.fail("Only node rank zero controls serving")
    )
    engine = _engine(engine_module, node_rank=1)
    assert engine.begin_weight_update() is False
    assert engine.end_weight_update() is False


class _Remote:
    def __init__(self, calls, name):
        self.calls = calls
        self.name = name

    def remote(self):
        self.calls.append(self.name)
        return self.name


class _FakeEngine:
    def __init__(self, calls):
        self.begin_weight_update = _Remote(calls, "begin")
        self.end_weight_update = _Remote(calls, "end")


@pytest.mark.parametrize(
    "quantization_config,expected",
    [
        (None, ["begin", "begin", "end", "end"]),
        ({"quant_method": "fp8"}, ["begin", "begin", "end", "end"]),
        ({"quant_method": "compressed-tensors"}, []),
    ],
)
def test_session_helpers_skip_compressed_tensors(monkeypatch, quantization_config, expected):
    module = pytest.importorskip("slime.utils.weight_sync")
    monkeypatch.setattr(module.ray, "get", lambda refs: refs)
    calls = []
    engines = [_FakeEngine(calls), _FakeEngine(calls)]
    module.begin_weight_update(engines, quantization_config)
    module.end_weight_update(engines, quantization_config)
    assert calls == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
