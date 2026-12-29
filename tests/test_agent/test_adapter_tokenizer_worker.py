"""CPU regressions for prompt rendering on the adapter's HTTP loop."""

import asyncio
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_agent._fakes import FakeSGLangServer, FakeTokenizer

from slime.agent.adapters import OpenAIAdapter, common
from slime.agent.adapters.tokenizer_worker import TokenizerWorker
from slime.observability.trace_utils import bind_trace
from slime.utils.types import Sample

NUM_GPUS = 0


class BlockingTokenizer(FakeTokenizer):
    """Hold the first render until the test explicitly lets it finish."""

    def __init__(self):
        super().__init__(outputs={(901,): "done"})
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.calls = []
        self.thread = None

    def apply_chat_template(self, messages, *, options=None, **kwargs):
        self.calls.append(messages[0]["content"])
        if len(self.calls) == 1:
            self.thread = threading.current_thread()
            self.loop.call_soon_threadsafe(self.started.set)
            assert self.release.wait(10), "event loop did not release the tokenizer"
        ids = super().apply_chat_template(messages, **kwargs)
        return [options["marker"], *ids] if options else ids


def post(client, sid, text):
    return asyncio.create_task(
        client.post("/v1/chat/completions", json={"user": sid, "messages": [{"role": "user", "content": text}]})
    )


async def wait_for_turns(adapter, sid, count):
    async def wait():
        while len(adapter.inflight.get(sid, ())) != count:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait(), 3)


def test_slow_render_allows_http_and_uses_session_snapshot(monkeypatch):
    async def run():
        tok = BlockingTokenizer()
        sample = Sample(index=0)
        async with FakeSGLangServer([[(-0.1, 901)]]) as upstream:
            adapter = OpenAIAdapter(tokenizer=tok, sglang_url=upstream.url)
            adapter.open_session("s", apply_chat_template_kwargs={"options": {"marker": 42}}, trace=bind_trace(sample))
            session = adapter.store["s"]
            original = common._session_prompt_ids

            def render(*args, **kwargs):
                snapshot = kwargs["session"]
                ids = original(*args, **kwargs)
                assert snapshot.prompt_prefixes is not session.prompt_prefixes
                assert snapshot.trace is None
                return ids

            monkeypatch.setattr(common, "_session_prompt_ids", render)
            async with TestClient(TestServer(adapter.app)) as client:
                turn = post(client, "s", "slow")
                try:
                    await asyncio.wait_for(tok.started.wait(), 3)
                    assert tok.thread is not threading.current_thread()
                    health = await asyncio.wait_for(client.get("/healthz"), 3)
                    assert await health.json() == {"ok": True}
                    assert not turn.done() and not upstream.requests
                    session.apply_chat_template_kwargs["options"]["marker"] = 17
                finally:
                    tok.release.set()
                assert (await turn).status == 200
            assert upstream.requests[0]["input_ids"][0] == 42
            assert adapter.manager.turn_count("s") == len(session.prompt_prefixes) == 1
            assert not tok.thread.is_alive()
            events = [e for e in sample.trace["events"] if e["name"] == "agent_tokenize"]
            assert [e["type"] for e in events] == ["span_start", "span_end"]
            attrs = events[-1]["attrs"]
            assert attrs["prompt_tokens"] == len(upstream.requests[0]["input_ids"])
            assert attrs["render_time"] > 0 and attrs["queue_time"] >= 0

    asyncio.run(run())


def test_disconnect_drops_waiter_but_keeps_running_render_counted(monkeypatch):
    monkeypatch.setattr(common, "TokenizerWorker", lambda: TokenizerWorker(max_pending=2))

    async def run():
        tok = BlockingTokenizer()
        async with FakeSGLangServer([[(-0.1, 901)]]) as upstream:
            adapter = OpenAIAdapter(tokenizer=tok, sglang_url=upstream.url, max_turns_per_sid=1)
            async with TestClient(TestServer(adapter.app)) as client:
                running = post(client, "a", "running")
                try:
                    await asyncio.wait_for(tok.started.wait(), 3)
                    queued = post(client, "b", "queued")
                    await wait_for_turns(adapter, "b", 1)
                    rejected = await post(client, "c", "overflow")
                    assert rejected.status == 503 and rejected.headers["Retry-After"] == "1"
                    assert "c" not in adapter.store
                    queued.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await queued
                    await wait_for_turns(adapter, "b", 0)

                    # The waiting slot is reusable immediately. The running slot
                    # stays occupied even after its HTTP request has gone away.
                    survivor = post(client, "c", "survivor")
                    await wait_for_turns(adapter, "c", 1)
                    running.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await running
                    await wait_for_turns(adapter, "a", 0)
                    assert (await post(client, "d", "overflow")).status == 503
                    assert tok.calls == ["running"] and not upstream.requests
                finally:
                    tok.release.set()
                assert (await survivor).status == 200
            assert tok.calls == ["running", "survivor"]
            assert upstream.routing_keys == ["c"]
            for sid in ("a", "b"):
                assert not adapter.manager.has_session(sid)
                assert not adapter.store[sid].prompt_prefixes

    asyncio.run(run())


@pytest.mark.parametrize("shutdown", ["session", "app"])
def test_shutdown_discards_queued_and_running_turns(monkeypatch, shutdown):
    async def run():
        tok = BlockingTokenizer()
        adapter = OpenAIAdapter(tokenizer=tok, sglang_url="unused")
        generate = AsyncMock()
        monkeypatch.setattr(common, "call_sglang_generate", generate)
        async with TestClient(TestServer(adapter.app)) as client:
            running = post(client, "s", "running")
            try:
                await asyncio.wait_for(tok.started.wait(), 3)
                queued = post(client, "s", "queued")
                await wait_for_turns(adapter, "s", 2)
                if shutdown == "session":
                    await asyncio.wait_for(adapter.shutdown_session("s"), 3)
                    assert (await post(client, "s", "late")).status == 503
                else:
                    closing = asyncio.create_task(client.server.close())
                    await wait_for_turns(adapter, "s", 0)
                    assert not closing.done()
                results = await asyncio.wait_for(asyncio.gather(running, queued, return_exceptions=True), 3)
                assert all(isinstance(r, aiohttp.ClientConnectionError) for r in results)
            finally:
                tok.release.set()
            if shutdown == "app":
                await asyncio.wait_for(closing, 3)

        generate.assert_not_called()
        assert tok.calls == ["running"]
        assert not tok.thread.is_alive()
        assert not adapter.manager.has_session("s")
        assert not adapter.store["s"].prompt_prefixes

    asyncio.run(run())


def test_retry_in_same_task_does_not_reuse_cancelled_render_slot():
    async def run():
        tok = BlockingTokenizer()
        worker = TokenizerWorker(max_pending=2)
        retrying = asyncio.Event()

        async def retry():
            with pytest.raises(asyncio.CancelledError):
                await worker.render(lambda: tok.apply_chat_template([{"content": "slow"}]))
            retrying.set()
            return await worker.render(lambda: [42])

        task = asyncio.create_task(retry())
        try:
            await asyncio.wait_for(tok.started.wait(), 3)
            task.cancel()
            task.cancel()
            await asyncio.wait_for(retrying.wait(), 3)
            with pytest.raises(web.HTTPServiceUnavailable):
                await worker.render(lambda: [0])
        finally:
            tok.release.set()
            assert await asyncio.wait_for(task, 3) == [42]
            await worker.cleanup(None)

    asyncio.run(run())


def test_render_failure_releases_capacity():
    def fail():
        raise ValueError("bad template")

    async def run():
        worker = TokenizerWorker(max_pending=1)
        try:
            with pytest.raises(ValueError, match="bad template"):
                await worker.render(fail)
            assert await worker.render(lambda: [42]) == [42]
        finally:
            await worker.cleanup(None)

    asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
