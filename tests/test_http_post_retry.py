import asyncio

import httpx
import pytest

import slime.utils.http_utils as http_utils

NUM_GPUS = 0


def _post_with_status(monkeypatch, status_code):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status_code, json={"error": "test"})

    async def no_sleep(seconds):
        pass

    monkeypatch.setattr(http_utils.asyncio, "sleep", no_sleep)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await http_utils._post(client, "http://engine/generate", {"text": "x"}, max_retries=3)

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        asyncio.run(run())
    assert exc_info.value.response.status_code == status_code
    return len(calls)


@pytest.mark.parametrize(
    "status_code, expected_attempts",
    [(400, 1), (404, 1), (422, 1), (408, 3), (429, 3), (500, 3), (503, 3), (200, 3)],
)
def test_remote_rm_retry_policy(monkeypatch, status_code, expected_attempts):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    import aiohttp

    from slime.rollout import rm_hub

    args = SimpleNamespace(rm_url="http://reward/score")
    sample = SimpleNamespace(prompt="x", response="y", label="z")
    request_info = SimpleNamespace(real_url=args.rm_url)
    response = MagicMock(spec=aiohttp.ClientResponse)
    if status_code == 200:
        # A JSON content type error is also a ClientResponseError.
        error = aiohttp.ContentTypeError(request_info, (), status=status_code)
        response.json.side_effect = error
    else:
        error = aiohttp.ClientResponseError(request_info, (), status=status_code)
        response.raise_for_status.side_effect = error

    session = MagicMock()
    session.post.return_value.__aenter__.return_value = response
    monkeypatch.setattr(rm_hub, "_get_shared_session", lambda: session)
    sleep = AsyncMock()
    monkeypatch.setattr(rm_hub.asyncio, "sleep", sleep)

    with pytest.raises(aiohttp.ClientResponseError) as exc_info:
        asyncio.run(rm_hub.remote_rm(args, sample, max_retries=3))
    assert exc_info.value is error
    assert session.post.call_count == expected_attempts
    assert sleep.await_count == expected_attempts - 1


@pytest.mark.parametrize("status_code", [400, 404, 422])
def test_post_does_not_retry_client_errors(monkeypatch, status_code):
    assert _post_with_status(monkeypatch, status_code) == 1


@pytest.mark.parametrize("status_code", [408, 429, 500, 503])
def test_post_retries_transient_errors(monkeypatch, status_code):
    assert _post_with_status(monkeypatch, status_code) == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
