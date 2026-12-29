"""Bounded synchronous retry with exponential jittered backoff.

Caller supplies ``should_retry`` so the retry policy stays decoupled from
what counts as retryable. Backoff/jitter mirror ``slime/rollout/rm_hub``.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def retry_with_backoff(
    thunk: Callable[[], T],
    *,
    should_retry: Callable[[Exception], bool],
    what: str,
    max_retries: int = 3,
    base_backoff: float = 2.0,
    max_backoff: float = 30.0,
) -> T:
    """Run ``thunk`` with bounded retries, gated by ``should_retry``.

    ``thunk`` must be safe to re-invoke on a retried failure — wrap an
    idempotent operation (e.g. a fresh, read-only status query),
    not a non-idempotent side effect.

    ``should_retry(exc)`` decides whether a raised ``Exception`` is retryable;
    anything it rejects propagates immediately, and the last retryable error is
    re-raised once ``max_retries`` attempts — the first call included — are
    exhausted. ``BaseException``s that are not ``Exception``s
    (``KeyboardInterrupt``, ``SystemExit``) are never intercepted. Backoff is
    exponential with an additive 0-1s jitter.
    """
    for attempt in range(max_retries):
        try:
            return thunk()
        except Exception as e:
            if not should_retry(e) or attempt + 1 >= max_retries:
                raise
            backoff = min(base_backoff * (2**attempt), max_backoff) + random.random()
            logger.warning(
                f"{what}: {type(e).__name__}, retrying in {backoff:.1f}s ({attempt + 1}/{max_retries}): {e}"
            )
            time.sleep(backoff)
    raise AssertionError("retry_with_backoff exhausted without return or raise")  # unreachable


def wait_for_engine_init(handles, servers):
    """Recover a lost init response only when every actor confirms completion."""
    import ray

    try:
        ray.get(handles)
    except ray.exceptions.ActorUnavailableError:
        # Re-reading a failed ObjectRef can only return the same failure.
        # Replaying init may launch a second worker. Probe the same actors
        # through fresh, read-only RPCs instead, including non-node-0 ranks.
        engines = [engine for server in servers for engine in server.all_engines if engine is not None]
        if len(engines) < len(handles):
            raise
        ready = retry_with_backoff(
            lambda: ray.get([engine.is_initialized.remote() for engine in engines]),
            should_retry=lambda exc: isinstance(exc, ray.exceptions.ActorUnavailableError),
            what="rollout engine startup confirmation",
        )
        if len(ready) != len(engines) or not all(ready):
            raise
