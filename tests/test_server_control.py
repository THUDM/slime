import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock, call
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import requests

from slime.backends.sglang_utils import server_control
from slime.utils import http_utils

NUM_GPUS = 0


@pytest.mark.parametrize("shutdown", ["exits", "fails", "actor_died"])
def test_colocated_engine_retirement_waits_for_gpu_release(monkeypatch, shutdown):
    from ray.exceptions import ActorDiedError

    from slime.backends.sglang_utils import engine_group

    engine = SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: "shutdown"))
    group = engine_group.ServerGroup(
        args=SimpleNamespace(num_gpus_per_node=1),
        pg=None,
        all_engines=[engine],
        num_gpus_per_engine=1,
        num_new_engines=0,
        worker_type="encoder",
        needs_offload=True,
    )
    events = []

    def wait(refs, *, num_returns, timeout):
        assert refs == ["shutdown"] and num_returns == 1 and timeout == 0.1
        events.append("wait for shutdown")
        return refs, []

    def get(ref, *, timeout):
        assert ref == "shutdown" and timeout == 0
        if shutdown == "fails":
            raise TimeoutError("server still holds GPUs")
        if shutdown == "actor_died":
            # The dead actor's server exits with it, so retirement completes.
            raise ActorDiedError()

    monkeypatch.setattr(engine_group.ray, "wait", wait)
    monkeypatch.setattr(engine_group.ray, "get", get)
    monkeypatch.setattr(engine_group.ray, "kill", lambda actor, **kw: events.append("kill actor"))
    if shutdown == "fails":
        with pytest.raises(TimeoutError, match="server still holds GPUs"):
            group.retire_engine(0, timeout=0.1)
    else:
        group.retire_engine(0, timeout=0.1)
    # The handle is killed either way, so the slot is left for recover().
    assert group.all_engines == [None]
    assert events == ["wait for shutdown", "kill actor"]


@pytest.fixture
def retirement_rpc(monkeypatch):
    from slime.backends.sglang_utils import engine_group

    calls = Mock()
    monkeypatch.setattr(engine_group, "unregister_worker", calls.unregister)
    monkeypatch.setattr(engine_group.ray, "wait", calls.wait)
    monkeypatch.setattr(engine_group.ray, "get", calls.get)
    monkeypatch.setattr(engine_group.ray, "kill", calls.kill)
    return calls


def _retirement_group(actors, *, needs_offload=False, worker_type="regular"):
    from slime.backends.sglang_utils.engine_group import ServerGroup

    return ServerGroup(
        args=SimpleNamespace(num_gpus_per_node=1),
        pg=None,
        all_engines=list(actors),
        num_gpus_per_engine=len(actors),
        num_new_engines=0,
        worker_type=worker_type,
        needs_offload=needs_offload,
        router_ip="router",
        router_port=8000,
        engine_urls={0: "http://worker"},
    )


@pytest.mark.unit
@pytest.mark.parametrize("nodes", [1, 2])
@pytest.mark.parametrize("needs_offload", [False, True])
@pytest.mark.parametrize("error", [None, requests.HTTPError, TimeoutError])
def test_retire_engine_always_cleans_the_target_slots(retirement_rpc, caplog, nodes, needs_offload, error):
    actors = [Mock() for _ in range(nodes)]
    group = _retirement_group(actors, needs_offload=needs_offload)
    neighbors = [Mock() for _ in range(nodes)]
    group.all_engines[:0] = neighbors
    group.engine_urls = {nodes: "http://target"}

    if error is None:
        group.retire_engine(1, timeout=0.5)
    else:
        failure = error("router unavailable")
        retirement_rpc.unregister.side_effect = failure
        with pytest.raises(error) as exc:
            group.retire_engine(1, timeout=0.5)
        assert exc.value is failure

    retirement_rpc.unregister.assert_called_once_with("http://router:8000", "http://target", timeout=0.5)
    for actor in actors:
        actor.shutdown.remote.assert_called_once_with()
    for neighbor in neighbors:
        neighbor.shutdown.remote.assert_not_called()
    refs = [actor.shutdown.remote.return_value for actor in actors]
    retirement_rpc.wait.assert_called_once_with(refs, num_returns=nodes, timeout=0.5)
    assert retirement_rpc.get.call_args_list == ([call(ref, timeout=0) for ref in refs] if needs_offload else [])
    assert retirement_rpc.kill.call_args_list == [call(actor, no_restart=True) for actor in actors]
    assert group.all_engines == neighbors + [None] * nodes
    if error is not None:
        assert "router unavailable" in caplog.text


@pytest.mark.unit
def test_retire_encoder_skips_router_and_empty_nodes(retirement_rpc):
    actor = Mock()
    group = _retirement_group([None, actor], worker_type="encoder")
    group.retire_engine(0, timeout=0.5)

    retirement_rpc.unregister.assert_not_called()
    actor.shutdown.remote.assert_called_once_with()
    retirement_rpc.wait.assert_called_once_with([actor.shutdown.remote.return_value], num_returns=1, timeout=0.5)
    retirement_rpc.kill.assert_called_once_with(actor, no_restart=True)
    assert group.all_engines == [None, None]


@pytest.mark.unit
@pytest.mark.parametrize("router_fails", [False, True])
@pytest.mark.parametrize("failure", ["submit", "wait", "get", "kill"])
def test_retire_engine_reports_teardown_failure_after_cleaning_both_nodes(retirement_rpc, failure, router_fails):
    first, second = Mock(), Mock()
    group = _retirement_group([first, second], needs_offload=True)
    if router_fails:
        retirement_rpc.unregister.side_effect = requests.HTTPError("router unavailable")
    calls = {
        "submit": first.shutdown.remote,
        "wait": retirement_rpc.wait,
        "get": retirement_rpc.get,
        "kill": retirement_rpc.kill,
    }
    calls[failure].side_effect = [RuntimeError(failure), None]

    with pytest.raises(RuntimeError, match=failure):
        group.retire_engine(0, timeout=0.5)

    first.shutdown.remote.assert_called_once_with()
    second.shutdown.remote.assert_called_once_with()
    if failure == "submit":
        retirement_rpc.wait.assert_called_once_with([second.shutdown.remote.return_value], num_returns=1, timeout=0.5)
        retirement_rpc.get.assert_called_once_with(second.shutdown.remote.return_value, timeout=0)
    assert retirement_rpc.kill.call_args_list == [call(first, no_restart=True), call(second, no_restart=True)]
    assert group.all_engines == [None, None]


def test_health_monitor_retires_failed_colocated_engines_and_keeps_running(monkeypatch):
    """A dead engine actor is retired, and a failed retire neither skips others nor stops monitoring."""
    from ray.exceptions import ActorDiedError, GetTimeoutError

    from slime.backends.sglang_utils import engine_group
    from slime.utils import health_monitor

    def engine(name):
        return SimpleNamespace(
            health_generate=SimpleNamespace(remote=lambda timeout: ("health", name)),
            shutdown=SimpleNamespace(remote=lambda: ("shutdown", name)),
        )

    def get(ref, *, timeout):
        for kind, name in ref if isinstance(ref, list) else [ref]:
            if kind == "health":
                raise RuntimeError(f"{name} engine failed its health check")
            if name.startswith("wedged"):
                raise GetTimeoutError("shutdown did not finish")
            raise ActorDiedError()

    monkeypatch.setattr(engine_group.ray, "wait", lambda refs, **kw: (refs, []))
    monkeypatch.setattr(engine_group.ray, "get", get)
    monkeypatch.setattr(engine_group.ray, "kill", lambda actor, **kw: None)
    group = engine_group.ServerGroup(
        args=SimpleNamespace(num_gpus_per_node=1),
        pg=None,
        all_engines=[engine("wedged"), engine("dead")],
        num_gpus_per_engine=1,
        num_new_engines=0,
        worker_type="encoder",
        needs_offload=True,
    )
    args = SimpleNamespace(
        rollout_health_check_interval=0.01,
        rollout_health_check_timeout=0.1,
        rollout_health_check_first_wait=0,
    )
    monitor = health_monitor.RolloutHealthMonitor(group, args)

    # The wedged engine's timed-out shutdown still stops the handoff, after
    # both failed engines leave their slots for recover().
    with pytest.raises(GetTimeoutError):
        monitor.check_once()
    assert group.all_engines == [None, None]

    group.all_engines[0] = engine("wedged-again")
    monitor.start()
    monitor.resume()
    try:
        deadline = time.monotonic() + 5
        while group.all_engines[0] is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        assert group.all_engines == [None, None]
        assert monitor._thread.is_alive()
    finally:
        monitor.stop()


def test_boundary_check_stops_handoff_after_unconfirmed_background_retire(monkeypatch):
    """A wedged engine retired by the monitor thread still makes the next boundary check raise."""
    from ray.exceptions import GetTimeoutError

    from slime.backends.sglang_utils import engine_group
    from slime.utils import health_monitor

    engine = SimpleNamespace(
        health_generate=SimpleNamespace(remote=lambda timeout: "health"),
        shutdown=SimpleNamespace(remote=lambda: "shutdown"),
    )

    def get(ref, *, timeout):
        if ref == "health":
            raise RuntimeError("engine failed its health check")
        raise GetTimeoutError("shutdown did not finish")

    monkeypatch.setattr(engine_group.ray, "wait", lambda refs, **kw: (refs, []))
    monkeypatch.setattr(engine_group.ray, "get", get)
    monkeypatch.setattr(engine_group.ray, "kill", lambda actor, **kw: None)
    group = engine_group.ServerGroup(
        args=SimpleNamespace(num_gpus_per_node=1),
        pg=None,
        all_engines=[engine],
        num_gpus_per_engine=1,
        num_new_engines=0,
        worker_type="encoder",
        needs_offload=True,
    )
    args = SimpleNamespace(
        rollout_health_check_interval=0.01,
        rollout_health_check_timeout=0.1,
        rollout_health_check_first_wait=0,
    )
    monitor = health_monitor.RolloutHealthMonitor(group, args)
    monitor.start()
    monitor.resume()
    try:
        deadline = time.monotonic() + 5
        while group.all_engines[0] is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert group.all_engines == [None]
        monitor.pause()
        # The slot is empty, but the server exit was never confirmed: the handoff must stop once.
        with pytest.raises(GetTimeoutError):
            monitor.check_once()
        monitor.check_once()
    finally:
        monitor.stop()


def test_boundary_check_clears_pending_background_error_when_check_raises(monkeypatch):
    """A boundary check that raises on another engine does not leave an earlier background error stale."""
    from ray.exceptions import GetTimeoutError

    from slime.backends.sglang_utils import engine_group
    from slime.utils import health_monitor

    engine = SimpleNamespace(
        health_generate=SimpleNamespace(remote=lambda timeout: "health"),
        shutdown=SimpleNamespace(remote=lambda: "shutdown"),
    )

    def get(ref, *, timeout):
        if ref == "health":
            raise RuntimeError("engine failed its health check")
        raise GetTimeoutError("boundary shutdown did not finish")

    monkeypatch.setattr(engine_group.ray, "wait", lambda refs, **kw: (refs, []))
    monkeypatch.setattr(engine_group.ray, "get", get)
    monkeypatch.setattr(engine_group.ray, "kill", lambda actor, **kw: None)
    group = engine_group.ServerGroup(
        args=SimpleNamespace(num_gpus_per_node=1),
        pg=None,
        all_engines=[engine],
        num_gpus_per_engine=1,
        num_new_engines=0,
        worker_type="encoder",
        needs_offload=True,
    )
    args = SimpleNamespace(
        rollout_health_check_interval=0.01,
        rollout_health_check_timeout=0.1,
        rollout_health_check_first_wait=0,
    )
    monitor = health_monitor.RolloutHealthMonitor(group, args)
    monitor._retire_error = GetTimeoutError("earlier background timeout")
    with pytest.raises(GetTimeoutError, match="boundary shutdown did not finish"):
        monitor.check_once()
    assert group.all_engines == [None]
    # Earlier background error was consumed with this boundary; a later check passes.
    monitor.check_once()


@pytest.mark.parametrize("failure", ["connection", "timeout", "status"])
def test_rollout_boundary_prunes_failed_router_workers(monkeypatch, failure):
    calls = []

    async def respond(request):
        calls.append((request.method, str(request.url)))
        if request.url.path == "/workers":
            return httpx.Response(
                200, json={"workers": [{"id": "good", "url": "http://good"}, {"id": "bad", "url": "http://bad"}]}
            )
        if request.method == "DELETE":
            return httpx.Response(200)
        if request.url.host == "bad":
            if failure == "connection":
                raise httpx.ConnectError("server stopped", request=request)
            if failure == "timeout":
                raise httpx.ReadTimeout("server stuck", request=request)
            return httpx.Response(503)
        return httpx.Response(200)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(server_control.httpx, "AsyncClient", lambda **kwargs: client)
    workers = asyncio.run(server_control.get_live_router_workers("http://router", timeout=0.1))
    assert workers == [{"id": "good", "url": "http://good"}]
    assert ("DELETE", "http://router/workers/bad") in calls
    assert ("DELETE", "http://router/workers/good") not in calls


def _router_response(status_code, payload):
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps(payload).encode()
    response.url = "http://router/workers"
    return response


def _fake_router(monkeypatch, *, post_status, post_body, workers):
    calls = []

    def fake_post(url, json):
        calls.append(("POST", url, json))
        return _router_response(post_status, post_body)

    def fake_get(url, timeout):
        calls.append(("GET", url))
        return _router_response(200, {"workers": workers})

    monkeypatch.setattr(server_control.requests, "post", fake_post)
    monkeypatch.setattr(server_control.requests, "get", fake_get)
    return calls


EXISTS = {"error": "Worker already exists at URL 'http://e:1'", "code": "WORKER_ALREADY_EXISTS"}


@pytest.mark.unit
@pytest.mark.parametrize("status", [200, 202])
def test_register_worker_posts_the_payload(monkeypatch, status):
    calls = _fake_router(monkeypatch, post_status=status, post_body={"worker_id": "w1"}, workers=[])

    server_control.register_worker("http://router", {"url": "http://e:1", "worker_type": "regular"})

    assert calls == [("POST", "http://router/workers", {"url": "http://e:1", "worker_type": "regular"})]


@pytest.mark.unit
def test_register_worker_keeps_the_registration_an_earlier_run_left(monkeypatch):
    # A router whose POST /workers is create-only (409 WORKER_ALREADY_EXISTS)
    # still holds an external engine registered by the previous run.
    payload = {"url": "http://e:1", "worker_type": "prefill", "bootstrap_port": 8998}
    calls = _fake_router(
        monkeypatch,
        post_status=409,
        post_body=EXISTS,
        workers=[{"id": "w1", "url": "http://e:1", "worker_type": "prefill", "bootstrap_port": 8998, "priority": 50}],
    )

    server_control.register_worker("http://router", payload)

    assert [call[0] for call in calls] == ["POST", "GET"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "existing",
    [
        {"id": "w1", "url": "http://e:1", "worker_type": "decode"},
        {"id": "w1", "url": "http://e:1", "worker_type": "prefill", "bootstrap_port": 9000},
        {"id": "w1", "url": "http://e:1", "worker_type": "prefill"},
    ],
)
def test_register_worker_refuses_a_registration_that_differs(monkeypatch, existing):
    _fake_router(monkeypatch, post_status=409, post_body=EXISTS, workers=[existing])

    with pytest.raises(requests.HTTPError):
        server_control.register_worker(
            "http://router", {"url": "http://e:1", "worker_type": "prefill", "bootstrap_port": 8998}
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "status, body",
    [(409, {"error": "in progress", "code": "WORKER_CREATE_IN_PROGRESS"}), (409, {}), (500, EXISTS)],
)
def test_register_worker_raises_any_other_refusal(monkeypatch, status, body):
    _fake_router(
        monkeypatch,
        post_status=status,
        post_body=body,
        workers=[{"id": "w1", "url": "http://e:1", "worker_type": "regular"}],
    )

    with pytest.raises(requests.HTTPError):
        server_control.register_worker("http://router", {"url": "http://e:1", "worker_type": "regular"})


@pytest.mark.parametrize("actor_failure", ["dead", "wedged"])
def test_boundary_health_check_bypasses_grace_and_cleans_dead_actor(monkeypatch, actor_failure):
    from slime.backends.sglang_utils import engine_group
    from slime.ray.serving import ServingCluster
    from slime.utils import health_monitor

    calls = []
    dead = SimpleNamespace(
        health_generate=SimpleNamespace(remote=lambda **kw: "dead"),
        shutdown=SimpleNamespace(remote=lambda: "shutdown"),
    )
    alive = SimpleNamespace(health_generate=SimpleNamespace(remote=lambda **kw: "alive"))
    group = engine_group.ServerGroup(
        args=SimpleNamespace(num_gpus_per_node=1),
        pg=None,
        num_gpus_per_engine=1,
        num_new_engines=0,
        all_engines=[dead, alive],
        worker_type="regular",
        engine_urls={0: "http://dead", 1: "http://alive"},
        router_ip="router",
        router_port=8000,
    )
    args = SimpleNamespace(
        rollout_health_check_interval=600, rollout_health_check_first_wait=600, rollout_health_check_timeout=0.1
    )
    monitor = health_monitor.RolloutHealthMonitor(group, args)
    serving = object.__new__(ServingCluster.__ray_metadata__.modified_class)
    serving.args = args
    serving._health_monitors = [monitor]
    serving.servers = {"model": group}

    def wait(refs, *, num_returns, timeout):
        assert timeout == 0.1
        if refs == ["shutdown"]:
            return [], refs
        assert refs == ["dead", "alive"] and num_returns == 2
        return (["alive"], ["dead"]) if actor_failure == "wedged" else (refs, [])

    def get(ref, *, timeout):
        if ref in {"dead", "shutdown"}:
            raise TimeoutError(actor_failure)
        return True

    def unregister(router_url, worker_url, *, timeout):
        calls.append(("unregister", router_url, worker_url))

    monkeypatch.setattr(health_monitor.ray, "wait", wait)
    monkeypatch.setattr(health_monitor.ray, "get", get)
    monkeypatch.setattr(health_monitor.ray, "kill", lambda engine, **kw: calls.append(("kill", engine)))
    monkeypatch.setattr(engine_group, "unregister_worker", unregister)
    monitor.start()
    try:
        snapshot = serving.finish_rollout()
        assert calls == [("unregister", "http://router:8000", "http://dead"), ("kill", dead)]
        assert snapshot["model"].all_engines == [None, alive]
    finally:
        monitor.stop()


@pytest.mark.unit
def test_abort_uses_supported_load_sections_and_waits_for_pd_transfers(monkeypatch):
    abort_calls = 0
    load_calls = 0

    async def post(url, payload, **kwargs):
        nonlocal abort_calls
        assert url == "http://engine/abort_request"
        assert payload == {"abort_all": True}
        abort_calls += 1

    async def get(url, **kwargs):
        nonlocal load_calls
        request = urlsplit(url)
        assert request.path == "/v1/loads"
        sections = set(parse_qs(request.query)["include"][0].split(","))
        # Match the public SGLang LoadSnapshot protocol, which has no
        # standalone "inflight" section. PD transfers live under "disagg".
        assert sections <= {"core", "disagg", "queues", "memory", "spec", "lora", "all"}
        assert {"core", "disagg", "queues"} <= sections
        load_calls += 1
        return {
            "loads": [
                {
                    "dp_rank": 0,
                    "num_running_reqs": 0,
                    "num_waiting_reqs": 0,
                    "disaggregation": {"prefill_inflight_queue_reqs": int(load_calls == 1)},
                    "queues": {"waiting": 0, "grammar": 0},
                }
            ]
        }

    monkeypatch.setattr(server_control, "post", post)
    monkeypatch.setattr(server_control, "get", get)

    asyncio.run(server_control.abort_server_until_idle("http://engine", retry_interval=0, timeout=0.1))
    assert abort_calls == load_calls == 2


@pytest.mark.unit
def test_num_requests_includes_disaggregated_and_inflight_queues():
    load = {
        "loads": [
            {
                "dp_rank": 0,
                "num_running_reqs": 0,
                "num_waiting_reqs": 0,
                "disaggregation": {"prefill_queue_reqs": 2},
            },
            {"dp_rank": 1, "inflight": [{"name": "transfer", "num_reqs": 3, "reqs": ["a", "b", "c"]}]},
        ]
    }

    assert server_control.num_requests_from_load(load) == 5
    assert server_control.non_idle_request_details(load) == [
        {"dp_rank": 0, "counters": {"disaggregation.prefill_queue_reqs": 2}},
        {"dp_rank": 1, "queue": "transfer", "num_reqs": 3, "reqs": ["a", "b", "c"]},
    ]


@pytest.mark.unit
def test_abort_retries_load_failure_until_idle(monkeypatch):
    calls = 0

    async def abort_once(url, request_timeout):
        return None

    async def get_load(url, request_timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary control-plane failure")
        return {"num_running_reqs": 0, "num_waiting_reqs": 0}

    monkeypatch.setattr(server_control, "_abort_server_once", abort_once)
    monkeypatch.setattr(server_control, "_get_server_load", get_load)

    asyncio.run(server_control.abort_server_until_idle("http://engine", retry_interval=0, timeout=1))
    assert calls == 2


@pytest.mark.unit
def test_abort_servers_surfaces_partial_failure(monkeypatch):
    async def abort(url, **kwargs):
        if url.endswith("bad"):
            raise TimeoutError("not idle")

    monkeypatch.setattr(server_control, "abort_server_until_idle", abort)
    with pytest.raises(RuntimeError, match="bad.*not idle"):
        asyncio.run(server_control.abort_servers_until_idle(["http://good", "http://bad"]))


@pytest.mark.unit
def test_http_post_forwards_timeout_and_closes_response():
    class Response:
        text = ""
        closed = False

        def raise_for_status(self):
            return None

        async def aread(self):
            return json.dumps({"ok": True}).encode()

        async def aclose(self):
            self.closed = True

    response = Response()

    class Client:
        async def post(self, url, **kwargs):
            assert kwargs["timeout"] == 2.5
            return response

    assert asyncio.run(http_utils._post(Client(), "http://engine", {}, max_retries=1, timeout=2.5)) == {"ok": True}
    assert response.closed


@pytest.mark.parametrize("concurrency", [2, 257])
def test_http_transport_preserves_streams_timeouts_and_connection_budget(concurrency):
    import httpx

    async def check():
        active = peak = accepted = 0
        tasks = set()

        async def serve(reader, writer):
            nonlocal active, peak, accepted
            task = asyncio.current_task()
            tasks.add(task)
            active += 1
            accepted += 1
            peak = max(peak, active)
            try:
                while True:
                    headers = await reader.readuntil(b"\r\n\r\n")
                    length = next(
                        (
                            int(line.split(b":", 1)[1])
                            for line in headers.split(b"\r\n")
                            if line.lower().startswith(b"content-length:")
                        ),
                        0,
                    )
                    body = await reader.readexactly(length)
                    if b"/slow " in headers:
                        await asyncio.sleep(0.1)
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
                    await writer.drain()
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            finally:
                active -= 1
                writer.close()
                await writer.wait_closed()
                tasks.discard(task)

        server = await asyncio.start_server(serve, "127.0.0.1", 0, backlog=2 * concurrency)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        try:
            async with httpx.AsyncClient(transport=http_utils._ShardedHTTPTransport(concurrency)) as client:

                async def request(i):
                    body = str(i).encode()
                    async with client.stream("POST", url, content=body) as response:
                        assert await response.aread() == body

                for _ in range(2):
                    await asyncio.gather(*(request(i) for i in range(concurrency + 3)))
                assert peak <= concurrency
                assert accepted <= concurrency  # The second wave reused live sockets.
                with pytest.raises(httpx.ReadTimeout):
                    await client.post(url + "/slow", content=b"x", timeout=0.01)
                assert (await client.post(url, content=b"after-timeout")).content == b"after-timeout"
        finally:
            server.close()
            await server.wait_closed()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert active == 0

    asyncio.run(check())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
