"""Regression test for _sampling_params ignoring explicit JSON null values for temperature/top_p/top_k."""

import sys
import types
from types import SimpleNamespace


def test_sampling_params_ignores_explicit_null_values_in_request_body(monkeypatch):
    """Explicit null sampling params in request JSON must not overwrite session defaults with None."""
    if "aiohttp" not in sys.modules:
        aiohttp_stub = types.ModuleType("aiohttp")
        web_stub = types.ModuleType("aiohttp.web")
        aiohttp_stub.web = web_stub
        monkeypatch.setitem(sys.modules, "aiohttp", aiohttp_stub)
        monkeypatch.setitem(sys.modules, "aiohttp.web", web_stub)

    from slime.agent.adapters.common import _sampling_params

    session = SimpleNamespace(sampling_defaults={"temperature": 0.7, "top_p": 0.9, "top_k": 50})
    body = {"temperature": None, "top_p": None, "top_k": None}
    sp = _sampling_params(session, body, max_token_keys=("max_tokens",), stop_keys=("stop",))
    assert sp["temperature"] == 0.7
    assert sp["top_p"] == 0.9
    assert sp["top_k"] == 50
    assert sp.get("top_p", 1.0) < 1
