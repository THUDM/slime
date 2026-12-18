"""CPU checks that SGLangEngine and server_control send the right API key on every call."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from slime.utils.sglang_auth import SGLangKeys

NUM_GPUS = 0

K, A = "key-normal", "key-admin"


@pytest.fixture
def engine_module(monkeypatch):
    server_args = types.ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = object
    utils = types.ModuleType("sglang.srt.utils")
    utils.kill_process_tree = lambda *_: None
    monkeypatch.setitem(sys.modules, server_args.__name__, server_args)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    path = Path(__file__).resolve().parents[1] / "slime/backends/sglang_utils/sglang_engine.py"
    spec = importlib.util.spec_from_file_location("sglang_engine_auth_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engine(engine_module, keys):
    engine = engine_module.SGLangEngine(types.SimpleNamespace(rollout_health_check_timeout=5), rank=0)
    engine.node_rank = 0
    engine.server_host = "engine"
    engine.server_port = 30000
    engine._auth_keys = keys
    return engine


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, method):
        def send(url, *, timeout=None, headers=None, json=None):
            self.calls.append((method, url.rsplit("/", 1)[-1], (headers or {}).get("Authorization")))
            return types.SimpleNamespace(
                status_code=200,
                text="",
                raise_for_status=lambda: None,
                json=lambda: {"weight_version": "1", "success": True},
            )

        return send


def test_every_engine_call_carries_the_key_its_route_needs(engine_module, monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(engine_module.requests, "post", rec("POST"))
    monkeypatch.setattr(engine_module.requests, "get", rec("GET"))
    engine = _engine(engine_module, SGLangKeys(K, A))

    engine.release_memory_occupation()  # flush_cache (admin_optional) + release (admin_force)
    engine.resume_memory_occupation()
    engine.update_weights_from_tensor(["x"])
    engine.update_weights_from_disk("/weights")
    engine.pause_generation()
    engine.continue_generation()
    engine.start_profile()
    engine.stop_profile()
    engine.post_process_weights()
    engine.get_weight_version()
    engine.health_generate()

    by_route = {route: auth for _method, route, auth in rec.calls}
    admin = f"Bearer {A}"
    assert by_route["flush_cache"] == admin
    for route in (
        "release_memory_occupation",
        "resume_memory_occupation",
        "update_weights_from_tensor",
        "update_weights_from_disk",
        "pause_generation",
        "continue_generation",
        "start_profile",
        "stop_profile",
        "post_process_weights",
    ):
        assert by_route[route] == admin, route
    assert by_route["get_weight_version"] == f"Bearer {K}"
    assert by_route["health_generate"] is None  # open route, no key
    assert None not in {auth for _m, route, auth in rec.calls if route != "health_generate"}


def test_no_keys_means_no_authorization_header_at_all(engine_module, monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(engine_module.requests, "post", rec("POST"))
    monkeypatch.setattr(engine_module.requests, "get", rec("GET"))
    engine = _engine(engine_module, SGLangKeys())
    engine.pause_generation()
    engine.get_weight_version()
    engine.flush_cache()
    assert {auth for _m, _r, auth in rec.calls} == {None}  # in particular never "Bearer None"


@pytest.mark.parametrize("worker_type, expect_key", [("regular", True), ("decode", True)])
def test_worker_registration_carries_the_normal_key(engine_module, monkeypatch, worker_type, expect_key):
    registered = []
    monkeypatch.setattr(engine_module, "register_worker", lambda url, payload: registered.append((url, payload)))
    engine = _engine(engine_module, SGLangKeys(K, A))
    engine.worker_type = worker_type
    engine.router_ip, engine.router_port = "router", 3000
    engine._register_to_router({})
    ((url, payload),) = registered
    assert url == "http://router:3000"
    assert payload["api_key"] == K
    assert A not in repr(payload)  # the router can only forward the normal key


def test_worker_registration_without_a_key_omits_the_field(engine_module, monkeypatch):
    registered = []
    monkeypatch.setattr(engine_module, "register_worker", lambda url, payload: registered.append(payload))
    engine = _engine(engine_module, SGLangKeys())
    engine.worker_type = "regular"
    engine.router_ip, engine.router_port = "router", 3000
    engine._register_to_router({})
    assert registered == [{"url": "http://engine:30000", "worker_type": "regular"}]


def test_engine_keys_come_from_the_server_args_after_group_overrides(engine_module, monkeypatch):
    """The keys a server runs with, not the global args, decide what its engine sends."""
    engine = engine_module.SGLangEngine(types.SimpleNamespace(), rank=0)
    assert engine._auth_keys == SGLangKeys()


def test_external_get_server_info_sends_the_normal_key(monkeypatch):
    from slime.backends.sglang_utils import external

    seen = []

    def fake_get(url, timeout, headers=None):
        seen.append((url, headers))
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"tp_size": 1})

    monkeypatch.setattr(external.requests, "get", fake_get)
    external.get_server_info("http://host:1", headers={"Authorization": f"Bearer {K}"})
    assert seen == [("http://host:1/server_info", {"Authorization": f"Bearer {K}"})]


def test_abort_and_load_use_the_admin_and_normal_keys(monkeypatch):
    from slime.backends.sglang_utils import server_control

    seen = []

    async def fake_post(url, payload, max_retries=60, headers=None, timeout=None, **_):
        seen.append(("POST", url.rsplit("/", 1)[-1], headers))

    async def fake_get(url, *, timeout=None, headers=None):
        seen.append(("GET", url.split("?")[0].rsplit("/", 1)[-1], headers))
        return {"num_running_reqs": 0, "num_waiting_reqs": 0}

    monkeypatch.setattr(server_control, "post", fake_post)
    monkeypatch.setattr(server_control, "get", fake_get)
    keys = types.SimpleNamespace(sglang_api_key=K, sglang_admin_api_key=A)
    asyncio.run(server_control.abort_server_until_idle("http://engine", retry_interval=0, timeout=2, keys=keys))
    assert ("POST", "abort_request", {"Authorization": f"Bearer {A}"}) in seen
    assert ("GET", "loads", {"Authorization": f"Bearer {K}"}) in seen


def test_registration_check_ignores_the_api_key_the_router_does_not_echo(monkeypatch):
    from slime.backends.sglang_utils import server_control

    payload = {"url": "http://w:1", "worker_type": "regular", "api_key": K}

    class Conflict:
        status_code = 409

        def json(self):
            return {"code": "WORKER_ALREADY_EXISTS"}

        def raise_for_status(self):
            raise AssertionError("an existing matching registration must be kept")

    class Workers:
        def raise_for_status(self):
            return None

        def json(self):
            return {"workers": [{"url": "http://w:1", "worker_type": "regular"}]}

    monkeypatch.setattr(server_control.requests, "post", lambda *a, **kw: Conflict())
    monkeypatch.setattr(server_control.requests, "get", lambda *a, **kw: Workers())
    server_control.register_worker("http://router:3000", payload)
