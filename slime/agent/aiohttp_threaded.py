"""Run an ``aiohttp.web.Application`` in a background daemon thread."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Any

from aiohttp import web
from aiohttp.web_log import AccessLogger


class FilteredAccessLogger(AccessLogger):
    SLOW_THRESHOLD_SEC = 120.0

    def log(self, request, response, time):
        if request.method == "HEAD":
            return
        if response.status == 200 and time <= self.SLOW_THRESHOLD_SEC:
            return
        super().log(request, response, time)


@dataclass
class AppHandle:
    host: str
    port: int
    thread: threading.Thread
    loop: asyncio.AbstractEventLoop
    runner: web.AppRunner

    def stop(self) -> None:
        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=15)


def run_app_in_thread(
    app: web.Application,
    *,
    host: str = "0.0.0.0",
    port: int = 0,
    thread_name: str = "aiohttp-app",
    start_timeout_sec: float = 15.0,
    runner_kwargs: dict[str, Any] | None = None,
) -> AppHandle:
    """Spin up ``app`` on a daemon thread; block until it is listening.

    ``runner_kwargs`` is forwarded to ``web.AppRunner`` (e.g. pass
    ``{"handler_cancellation": True}`` to make a client disconnect cancel
    the in-flight handler coroutine). A startup timeout raises ``TimeoutError``
    and signals the worker to cancel setup and release its resources.
    """
    runner = web.AppRunner(app, **(runner_kwargs or {}))
    loop = asyncio.new_event_loop()
    started = threading.Event()

    async def _start() -> int:
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        for sock in site._server.sockets:  # type: ignore[attr-defined]
            return sock.getsockname()[1]
        return port

    startup = loop.create_task(_start())
    startup.add_done_callback(lambda _: started.set())

    def _run() -> None:
        asyncio.set_event_loop(loop)
        try:
            loop.run_forever()
        finally:
            # A timeout may race with a successful bind. Drain setup before
            # cleaning up the runner so a late listener cannot outlive it.
            try:
                startup.cancel()
                loop.run_until_complete(asyncio.gather(startup, return_exceptions=True))
                loop.run_until_complete(runner.cleanup())
            finally:
                loop.close()

    thread = threading.Thread(target=_run, name=thread_name, daemon=True)
    thread.start()
    try:
        if not started.wait(timeout=start_timeout_sec):
            raise TimeoutError(f"{thread_name} did not start within {start_timeout_sec}s")
        actual_port = startup.result()
    except BaseException:
        loop.call_soon_threadsafe(loop.stop)
        raise
    return AppHandle(host=host, port=actual_port, thread=thread, loop=loop, runner=runner)
