import asyncio
import threading
from argparse import Namespace
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from slime.backends.megatron_utils.server import megatron_server

NUM_GPUS = 0


def test_update_finishes_and_frees_the_server_when_its_client_disconnects(monkeypatch):
    # get_loads.remote() returns the loads themselves; ray.get passes them through.
    monkeypatch.setattr(megatron_server.ray, "get", lambda value: value)
    idle = {"queue_size": 0, "inflight_size": 0}
    sample_manager = SimpleNamespace(get_loads=SimpleNamespace(remote=lambda: idle))
    args = Namespace(load="/ckpt/old", ref_load="/ckpt/old", megatron_server_update_timeout_s=60.0)
    loading = threading.Event()
    release = threading.Event()
    loaded = []

    def update_from_disk(model_path):
        loading.set()
        assert release.wait(10)
        loaded.append(model_path)
        return {"loaded": model_path}

    async def exercise():
        app = megatron_server._build_http_app(sample_manager, args, update_from_disk_fn=update_from_disk)
        # The teacher server's runner cancels a handler whose client disconnects.
        async with TestServer(app, handler_cancellation=True) as server:
            async with aiohttp.ClientSession() as client:
                # The client gives up while the checkpoint load runs in its thread.
                with pytest.raises(asyncio.TimeoutError):
                    await client.post(
                        server.make_url("/update_weights_from_disk"),
                        json={"model_path": "/ckpt/new"},
                        timeout=aiohttp.ClientTimeout(total=1),
                    )
                assert loading.is_set()
                release.set()
                for _ in range(100):
                    async with client.post(server.make_url("/generate"), json={}) as response:
                        if response.status != 503:
                            break
                    await asyncio.sleep(0.05)
                # Not "updating" any more: the request reaches input validation.
                assert response.status == 400
                async with client.get(server.make_url("/info")) as response:
                    assert (await response.json())["args"]["load"] == "/ckpt/new"
                async with client.post(
                    server.make_url("/update_weights_from_disk"), json={"model_path": "/ckpt/next"}
                ) as response:
                    assert response.status == 200, await response.text()

    asyncio.run(exercise())
    assert loaded == ["/ckpt/new", "/ckpt/next"]


def test_cancelling_update_task_cleans_up_state_and_resolves_future(monkeypatch):
    """Cancelling run_update mid-load must not raise UnboundLocalError or leave the server locked."""
    monkeypatch.setattr(megatron_server.ray, "get", lambda value: value)
    orig_read_json = megatron_server._read_json_payload
    update_requests_received = 0

    async def tracked_read_json(request):
        nonlocal update_requests_received
        payload = await orig_read_json(request)
        if request.path == "/update_weights_from_disk":
            update_requests_received += 1
        return payload

    monkeypatch.setattr(megatron_server, "_read_json_payload", tracked_read_json)
    idle = {"queue_size": 0, "inflight_size": 0}
    sample_manager = SimpleNamespace(get_loads=SimpleNamespace(remote=lambda: idle))
    args = Namespace(load="/ckpt/old", ref_load="/ckpt/old", megatron_server_update_timeout_s=60.0)
    loading = threading.Event()
    release = threading.Event()
    loaded = []

    def update_from_disk(model_path):
        loading.set()
        assert release.wait(10)
        loaded.append(model_path)
        return {"loaded": model_path}

    async def exercise():
        app = megatron_server._build_http_app(sample_manager, args, update_from_disk_fn=update_from_disk)
        async with TestServer(app, handler_cancellation=True) as server:
            async with aiohttp.ClientSession() as client:
                url = server.make_url("/update_weights_from_disk")

                async def post_update(path):
                    async with client.post(url, json={"model_path": path}) as resp:
                        return resp.status, await resp.json()

                leader = asyncio.create_task(post_update("/ckpt/new"))
                coalesced = None
                try:
                    for _ in range(100):
                        if loading.is_set():
                            break
                        await asyncio.sleep(0.01)
                    assert loading.is_set()

                    # Send a coalesced request for the same path so we verify update_future resolves.
                    coalesced = asyncio.create_task(post_update("/ckpt/new"))
                    for _ in range(100):
                        if update_requests_received >= 2:
                            break
                        await asyncio.sleep(0.01)
                    assert update_requests_received >= 2
                    await asyncio.sleep(0.02)

                    update_tasks = [t for t in asyncio.all_tasks() if t.get_coro().__name__ == "run_update"]
                    assert len(update_tasks) == 1
                    update_task = update_tasks[0]

                    # Cancel the background run_update task itself while after_loads is still unbound.
                    update_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await update_task

                    # Coalesced caller receives the cancellation error instead of hanging.
                    coalesced_status, coalesced_body = await asyncio.wait_for(coalesced, timeout=5)
                    assert coalesced_status == 503
                    assert "cancelled" in coalesced_body["error"]

                    # Leader handler exits when its shielded update_task is cancelled.
                    try:
                        await asyncio.wait_for(leader, timeout=5)
                    except (aiohttp.ClientError, asyncio.CancelledError):
                        pass

                    # Server is unlocked: /generate reaches input validation (400), not 503.
                    async with client.post(server.make_url("/generate"), json={}) as response:
                        assert response.status == 400
                    # /info was not updated to the cancelled checkpoint.
                    async with client.get(server.make_url("/info")) as response:
                        assert (await response.json())["args"]["load"] == "/ckpt/old"

                    # Allow the worker thread to exit and verify a subsequent update succeeds.
                    release.set()
                    next_status, next_body = await post_update("/ckpt/next")
                    assert next_status == 200, next_body
                    async with client.get(server.make_url("/info")) as response:
                        assert (await response.json())["args"]["load"] == "/ckpt/next"
                finally:
                    release.set()
                    for task in (leader, coalesced):
                        if task is not None and not task.done():
                            task.cancel()
                            try:
                                await task
                            except (aiohttp.ClientError, asyncio.CancelledError):
                                pass

    asyncio.run(exercise())
    assert "/ckpt/next" in loaded


@pytest.mark.parametrize("bad_timeout", ["not-a-number", True, -1, 0, "nan", "inf", 10**400])
def test_invalid_timeout_returns_400_without_wedging_server(monkeypatch, bad_timeout):
    monkeypatch.setattr(megatron_server.ray, "get", lambda value: value)
    idle = {"queue_size": 0, "inflight_size": 0}
    sample_manager = SimpleNamespace(get_loads=SimpleNamespace(remote=lambda: idle))
    args = Namespace(load="/ckpt/old", ref_load="/ckpt/old", megatron_server_update_timeout_s=60.0)
    loaded = []

    def update_from_disk(model_path):
        loaded.append(model_path)
        return {"loaded": model_path}

    async def exercise():
        app = megatron_server._build_http_app(sample_manager, args, update_from_disk_fn=update_from_disk)
        async with TestServer(app, handler_cancellation=True) as server:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    server.make_url("/update_weights_from_disk"),
                    json={"model_path": "/ckpt/new", "timeout_s": bad_timeout},
                ) as response:
                    assert response.status == 400
                # Server must not be stuck in "updating" state.
                async with client.post(server.make_url("/generate"), json={}) as response:
                    assert response.status == 400
                async with client.post(
                    server.make_url("/update_weights_from_disk"),
                    json={"model_path": "/ckpt/new"},
                ) as response:
                    assert response.status == 200, await response.text()

    asyncio.run(exercise())
    assert loaded == ["/ckpt/new"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
