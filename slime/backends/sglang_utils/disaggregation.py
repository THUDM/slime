"""PD and EPD-specific SGLang deployment sequencing."""

import logging
from typing import Any

import ray

from slime.backends.sglang_utils.engine_group import ServerGroup, ServerGroupPlacement
from slime.backends.sglang_utils.sglang_config import ModelConfig

logger = logging.getLogger(__name__)


def start_pd_server_groups(
    model_config: ModelConfig,
    placement: ServerGroupPlacement,
    router_ip: str,
    router_port: int,
    port_cursors: dict[int, int],
) -> tuple[list[ServerGroup], list[Any], dict[int, int]]:
    """Start prefill/decode groups without waiting for final engine initialization."""
    server_groups = []
    init_handles = []
    for group_config in model_config.server_groups:
        group = placement.create(group_config, router_ip, router_port)
        handles, port_cursors = group.start_engines(port_cursors)
        init_handles.extend(handles)
        server_groups.append(group)
    return server_groups, init_handles, port_cursors


def start_epd_server_groups(
    model_config: ModelConfig,
    placement: ServerGroupPlacement,
    router_ip: str,
    router_port: int,
    port_cursors: dict[int, int],
) -> tuple[list[ServerGroup], list[Any], dict[int, int]]:
    """Start encoder groups first, then inject their URLs into LLM groups."""
    # Placement advances GPU and rank offsets in configuration order, including for placeholders.
    server_groups = [placement.create(config, router_ip, router_port) for config in model_config.server_groups]

    encoder_urls: list[str] = []
    for group in server_groups:
        if group.worker_type != "encoder":
            continue
        handles, port_cursors = group.start_engines(port_cursors)
        if handles:
            ray.get(handles)
        urls = ray.get([engine.get_url.remote() for engine in group.engines])
        encoder_urls.extend(url for url in urls if url is not None)

    logger.info(f"EPD phase 1 done: collected {len(encoder_urls)} encoder URLs: {encoder_urls}")

    init_handles = []
    for group in server_groups:
        if group.worker_type == "encoder":
            continue
        if encoder_urls and group.worker_type in ("prefill", "regular"):
            group.sglang_overrides.setdefault("language_only", True)
            group.sglang_overrides.setdefault("encoder_urls", encoder_urls)
        handles, port_cursors = group.start_engines(port_cursors)
        init_handles.extend(handles)

    return server_groups, init_handles, port_cursors
