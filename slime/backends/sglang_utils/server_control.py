import asyncio
import logging
from typing import Any

import httpx
import requests

from slime.utils.http_utils import get, post
from slime.utils.sglang_auth import KeySource, sglang_auth_headers

logger = logging.getLogger(__name__)

ABORT_RETRY_INTERVAL_SECONDS = 3
DEFAULT_ABORT_TIMEOUT_SECONDS = 180.0
DEFAULT_CONTROL_REQUEST_TIMEOUT_SECONDS = 10.0


def register_worker(router_url: str, payload: dict[str, Any]) -> None:
    """Register a worker with the router, keeping a matching registration it already holds.

    An external engine outlives the run that registered it, and a run that ends
    uncleanly leaves its registrations behind. A router whose POST /workers is
    create-only answers the next run's POST with 409 WORKER_ALREADY_EXISTS; the
    registration it holds is kept when it matches this payload.
    """
    response = requests.post(f"{router_url}/workers", json=payload)
    if response.status_code == 409 and _holds_registration(router_url, payload, response):
        logger.info(f"Router {router_url} already has worker {payload['url']} registered; keeping it.")
        return
    response.raise_for_status()


def _holds_registration(router_url: str, payload: dict[str, Any], conflict: requests.Response) -> bool:
    try:
        code = conflict.json().get("code")
    except ValueError:
        return False
    if code != "WORKER_ALREADY_EXISTS":
        return False
    response = requests.get(f"{router_url}/workers", timeout=DEFAULT_CONTROL_REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    # The router never echoes a worker's api_key back, so it cannot take part in the comparison.
    expected = {key: value for key, value in payload.items() if key != "api_key"}
    return any(
        all(worker.get(key) == value for key, value in expected.items()) for worker in response.json()["workers"]
    )


def unregister_worker(router_url: str, worker_url: str, *, timeout: float) -> None:
    """Remove a worker even when its engine actor can no longer answer RPCs."""
    with requests.Session() as client:
        client.trust_env = False
        response = client.get(f"{router_url}/workers", timeout=timeout)
        response.raise_for_status()
        for worker in response.json()["workers"]:
            if worker["url"] == worker_url:
                response = client.delete(f"{router_url}/workers/{worker['id']}", timeout=timeout)
                # Another health check may already have removed this worker.
                if response.status_code != 404:
                    response.raise_for_status()


async def get_live_router_workers(router_url: str, *, timeout: float) -> list[dict]:
    """Prune failed workers before rollout drains requests through the router.

    This precedes the manager's end-of-rollout check: the rollout function itself
    must finish abort/drain before it can return to that manager. Probe HTTP
    directly so cleanup never waits for a dead engine actor to answer an RPC.
    """
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        response = await client.get(f"{router_url}/workers")
        response.raise_for_status()

        async def check(worker):
            try:
                response = await client.get(f"{worker['url']}/health_generate")
                response.raise_for_status()
            except httpx.HTTPError as error:
                # A registered URL is not proof of a live server. Remove it
                # before abort/drain can wait on requests the server cannot finish.
                logger.warning("Removing failed rollout worker %s: %s", worker["url"], error)
                response = await client.delete(f"{router_url}/workers/{worker['id']}")
                if response.status_code != 404:
                    response.raise_for_status()
                return None
            return worker

        # Probe concurrently so multiple failed servers do not multiply the wait.
        workers = await asyncio.gather(*(check(worker) for worker in response.json()["workers"]))
        return [worker for worker in workers if worker is not None]


def num_requests_from_load(load: Any) -> int:
    if isinstance(load, list):
        return sum(num_requests_from_load(item) for item in load)

    if not isinstance(load, dict):
        return 0

    if "loads" in load:
        return num_requests_from_load(load["loads"])

    for key in ("num_reqs", "num_total_reqs", "total_reqs"):
        value = load.get(key)
        if isinstance(value, int):
            core_requests = value
            break
    else:
        running = load.get("num_running_reqs", load.get("total_running_reqs"))
        waiting = load.get("num_waiting_reqs", load.get("total_waiting_reqs"))
        core_requests = (running if isinstance(running, int) else 0) + (waiting if isinstance(waiting, int) else 0)

    # The core count can be zero while disaggregated prefill transfers are
    # still alive. Inspect all detailed counters; max avoids double-counting
    # requests represented in more than one view while preserving idle checks.
    detailed_counts = [core_requests]
    live_request_keys = {
        "num_reqs",
        "num_running_reqs",
        "num_waiting_reqs",
        "num_total_reqs",
        "total_reqs",
        "total_running_reqs",
        "total_waiting_reqs",
        "waiting",
        "grammar",
    }
    for key, value in load.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and (key in live_request_keys or key.endswith("_queue_reqs")):
            detailed_counts.append(value)
        elif key in {"disaggregation", "disagg", "queues", "inflight"}:
            detailed_counts.append(num_requests_from_load(value))
    return max(detailed_counts, default=0)


def non_idle_request_details(load: Any) -> list[dict[str, Any]]:
    """Return a compact view of non-empty SGLang queues."""
    if not isinstance(load, dict):
        return []
    loads = load.get("loads", [load])
    if not isinstance(loads, list):
        return []

    details: list[dict[str, Any]] = []
    for rank_load in loads:
        if not isinstance(rank_load, dict):
            continue
        dp_rank = rank_load.get("dp_rank")
        rank_has_detail = False
        inflight = rank_load.get("inflight")
        if isinstance(inflight, list):
            for queue in inflight:
                if not isinstance(queue, dict):
                    continue
                reqs = queue.get("reqs") if isinstance(queue.get("reqs"), list) else []
                count = queue.get("num_reqs", len(reqs))
                if isinstance(count, int) and count > 0:
                    rank_has_detail = True
                    details.append(
                        {"dp_rank": dp_rank, "queue": queue.get("name", "unknown"), "num_reqs": count, "reqs": reqs}
                    )
        if rank_has_detail:
            continue

        counters: dict[str, int] = {}
        for section_name in ("disaggregation", "queues"):
            section = rank_load.get(section_name)
            if not isinstance(section, dict):
                continue
            for key, value in section.items():
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    counters[f"{section_name}.{key}"] = value
        for key in ("num_running_reqs", "num_waiting_reqs", "num_total_reqs"):
            value = rank_load.get(key)
            if isinstance(value, int) and value > 0:
                counters[key] = value
        if counters:
            details.append({"dp_rank": dp_rank, "counters": counters})
    return details


async def _abort_server_once(url: str, request_timeout: float, keys: KeySource = None) -> None:
    await asyncio.wait_for(
        post(
            f"{url}/abort_request",
            {"abort_all": True},
            max_retries=1,
            timeout=request_timeout,
            headers=sglang_auth_headers(keys, "/abort_request") or None,
        ),
        timeout=request_timeout,
    )


async def _get_server_load(url: str, request_timeout: float, keys: KeySource = None) -> Any:
    return await asyncio.wait_for(
        get(
            f"{url}/v1/loads?include=core,disagg,queues",
            timeout=request_timeout,
            headers=sglang_auth_headers(keys, "/v1/loads") or None,
        ),
        timeout=request_timeout,
    )


async def abort_server_until_idle(
    url: str,
    retry_interval: float = ABORT_RETRY_INTERVAL_SECONDS,
    *,
    timeout: float = DEFAULT_ABORT_TIMEOUT_SECONDS,
    request_timeout: float = DEFAULT_CONTROL_REQUEST_TIMEOUT_SECONDS,
    keys: KeySource = None,
) -> None:
    if timeout <= 0 or request_timeout <= 0:
        raise ValueError("abort and control-request timeouts must be positive")

    loop = asyncio.get_running_loop()
    # Abort acknowledgements do not prove the scheduler is idle. Bound retries
    # with one overall deadline while checking all outstanding request queues.
    deadline = loop.time() + timeout
    attempt = 1
    last_error: Exception | None = None
    last_num_requests: int | None = None
    last_load: Any = None
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            detail = (
                f"last observed request count={last_num_requests}"
                if last_num_requests is not None
                else f"last error={last_error!r}"
            )
            if last_load is not None:
                detail += f", non-idle queues={non_idle_request_details(last_load)!r}"
            raise TimeoutError(f"Timed out draining SGLang server {url} after {timeout:.1f}s ({detail})")

        logger.info(f"Abort request for SGLang server {url}")
        per_request_timeout = min(request_timeout, remaining)
        try:
            await _abort_server_once(url, per_request_timeout, keys)
        except Exception as e:
            # Retry within the deadline; a transient abort failure does not
            # prove that the server is either busy or already idle.
            last_error = e
            logger.warning(f"Failed to abort SGLang server at {url}: {e}")

        try:
            remaining = deadline - loop.time()
            if remaining <= 0:
                continue
            load = await _get_server_load(url, min(request_timeout, remaining), keys)
            num_requests = num_requests_from_load(load)
        except Exception as e:
            # An unavailable load response cannot be treated as zero requests.
            last_error = e
            logger.warning(f"Failed to get SGLang server load from {url}: {e}")
        else:
            last_load = load
            last_num_requests = num_requests
            if num_requests <= 0:
                return
            logger.info(
                "SGLang server %s still has %d requests after abort attempt %d; "
                "non-idle queues=%r; retrying in %s seconds.",
                url,
                num_requests,
                attempt,
                non_idle_request_details(load),
                retry_interval,
            )

        remaining = deadline - loop.time()
        if remaining > 0:
            await asyncio.sleep(min(retry_interval, remaining))
        attempt += 1


async def abort_servers_until_idle(
    urls: list[str],
    *,
    timeout: float = DEFAULT_ABORT_TIMEOUT_SECONDS,
    request_timeout: float = DEFAULT_CONTROL_REQUEST_TIMEOUT_SECONDS,
    keys: KeySource = None,
) -> None:
    # Let every server finish its own bounded drain, then report all failures.
    # Proceeding after only some servers became idle would make controls unsafe.
    results = await asyncio.gather(
        *(abort_server_until_idle(url, timeout=timeout, request_timeout=request_timeout, keys=keys) for url in urls),
        return_exceptions=True,
    )
    failures = [(url, result) for url, result in zip(urls, results, strict=True) if isinstance(result, BaseException)]
    if failures:
        detail = "; ".join(f"{url}: {error}" for url, error in failures)
        raise RuntimeError(f"Failed to abort all SGLang servers to a confirmed idle state: {detail}") from failures[0][
            1
        ]
