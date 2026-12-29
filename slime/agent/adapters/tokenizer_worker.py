"""Bounded, single-threaded prompt rendering for one adapter."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

from aiohttp import web

from slime.observability.trace_utils import TraceSpanContext


def _timed_render(fn: Callable[[], list[int]]) -> tuple[list[int], float, float]:
    started = time.monotonic()
    ids = fn()
    return ids, started, time.monotonic()


class TokenizerWorker:
    def __init__(self, max_pending: int = 64) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-tokenizer")
        self._slot = asyncio.Lock()
        self._requests: set[asyncio.Task] = set()
        self._available = max_pending
        self._closed = False

    def check_available(self) -> None:
        if self._closed or self._available <= 0:
            raise web.HTTPServiceUnavailable(text="tokenizer unavailable", headers={"Retry-After": "1"})

    async def render(self, fn: Callable[[], list[int]], *, span: TraceSpanContext | None = None) -> list[int]:
        self.check_available()
        # Handler lifetime and executor capacity differ after a disconnect.
        task = asyncio.current_task()
        self._requests.add(task)
        queued = time.monotonic()
        try:
            future = await self._submit(fn)
            ids, started, finished = await asyncio.shield(future)
        finally:
            self._requests.remove(task)

        if span is not None:
            span.update({"prompt_tokens": len(ids), "queue_time": started - queued, "render_time": finished - started})
        return ids

    async def _submit(self, fn: Callable[[], list[int]]) -> asyncio.Future:
        # Queue on the event loop so cancelled waiters leave no prompts in
        # the executor's unbounded queue.
        self._available -= 1
        try:
            await self._slot.acquire()
        except BaseException:
            self._available += 1
            raise

        try:
            future = asyncio.get_running_loop().run_in_executor(self._executor, _timed_render, fn)
        except BaseException:
            self._release()
            raise

        # A running thread cannot be cancelled. The shielded future owns the
        # slot until physical completion, even if the handler has gone away.
        future.add_done_callback(self._release)
        return future

    def _release(self, done: asyncio.Future | None = None) -> None:
        self._slot.release()
        self._available += 1
        if done is not None and not done.cancelled():
            done.exception()  # Observe failures after a disconnect.

    def cancel(self, tasks: Iterable[asyncio.Task]) -> None:
        for task in self._requests.intersection(tasks):
            task.cancel()

    async def shutdown(self, app: web.Application) -> None:
        self._closed = True
        self.cancel(self._requests)
        # The threaded app runner may stop its loop on a shutdown timeout.
        # Signal the thread now so it still exits when a long render finishes.
        self._executor.shutdown(wait=False)

    async def cleanup(self, app: web.Application) -> None:
        if not self._closed:
            await self.shutdown(app)
        # Wait asynchronously for the last render before joining the idle thread.
        async with self._slot:
            self._executor.shutdown()
