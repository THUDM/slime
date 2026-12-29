import asyncio
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import slime.utils.http_utils as http_utils

NUM_GPUS = 0


def _set_post_actors(monkeypatch, *remotes):
    actors = [SimpleNamespace(do_post=SimpleNamespace(remote=fn)) for fn in remotes]
    monkeypatch.setattr(http_utils, "_distributed_post_enabled", True)
    monkeypatch.setattr(http_utils, "_post_actors", actors)
    monkeypatch.setattr(http_utils, "_post_actor_idx", 0)


def _post_with_status(monkeypatch, status_code, *, distributed=False, max_retries=3):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status_code, json={"error": "test"})

    async def no_sleep(seconds):
        pass

    monkeypatch.setattr(http_utils.asyncio, "sleep", no_sleep)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            monkeypatch.setattr(http_utils, "_http_client", client)
            if distributed:
                _set_post_actors(monkeypatch, AsyncMock(wraps=partial(http_utils._post, client)))
            else:
                monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
            await http_utils.post("http://engine/generate", {"text": "x"}, max_retries=max_retries)

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        asyncio.run(run())
    assert exc_info.value.response.status_code == status_code
    if distributed:
        http_utils._post_actors[0].do_post.remote.assert_awaited_once()
    return len(calls)


@pytest.mark.parametrize("status_code", [400, 404, 422])
def test_post_does_not_retry_client_errors(monkeypatch, status_code):
    assert _post_with_status(monkeypatch, status_code) == 1


@pytest.mark.parametrize("status_code", [408, 429, 500, 503])
def test_post_retries_transient_errors(monkeypatch, status_code):
    assert _post_with_status(monkeypatch, status_code) == 3


@pytest.mark.parametrize("status_code, budget, expected", [(400, 3, 1), (503, 1, 1), (503, 3, 3)])
def test_distributed_post_does_not_restart_retries_locally(monkeypatch, status_code, budget, expected):
    assert _post_with_status(monkeypatch, status_code, distributed=True, max_retries=budget) == expected


def test_distributed_post_raises_for_returned_error_response(monkeypatch):
    url = "http://engine/generate"
    response = httpx.Response(400, request=httpx.Request("POST", url), json={"error": "invalid prompt"})
    _set_post_actors(monkeypatch, AsyncMock(return_value=response))
    with pytest.raises(httpx.HTTPStatusError) as error:
        asyncio.run(http_utils.post(url, {}))
    assert error.value.response.json() == {"error": "invalid prompt"}


def test_distributed_post_drops_dead_actor_and_keeps_healthy_peer(monkeypatch):
    from ray.exceptions import ActorDiedError

    _set_post_actors(monkeypatch, AsyncMock(side_effect=ActorDiedError()), AsyncMock(return_value="remote"))
    peer = http_utils._post_actors[1]

    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json="local"))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(http_utils, "_http_client", client)
            assert await http_utils.post("http://engine/generate", {}) == "local"
            assert http_utils._post_actors == [peer]
            assert await http_utils.post("http://engine/generate", {}) == "remote"

    asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
