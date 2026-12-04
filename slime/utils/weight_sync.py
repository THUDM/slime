"""Cache refresh and weight-update session policy shared by the weight transports."""

from collections.abc import Sequence

import ray


def should_flush_cache(flush_cache_interval: int, weight_version: int, initial_weight_version: int = 0) -> bool:
    """Refresh at startup and every N subsequent syncs; nonpositive preserves KV.

    The first publication flushes even when resuming with a nonzero version.
    The subsequent schedule keeps its phase relative to version 1.
    A full refresh aborts requests; other updates pause them in place.
    """
    return weight_version == initial_weight_version + 1 or (
        flush_cache_interval > 0 and (weight_version - 1) % flush_cache_interval == 0
    )


def uses_legacy_quant_post_process(quantization_config: dict | None) -> bool:
    """compressed-tensors (int4/fp4) updates restore/finalize via ``post_process_weights``."""
    return bool(quantization_config) and quantization_config.get("quant_method") in ["compressed-tensors"]


def begin_weight_update(rollout_engines: Sequence, quantization_config: dict | None) -> None:
    """Open SGLang weight-update sessions (required by stock SGLang for tensor/distributed loads).

    Skipped for the compressed-tensors path, which keeps its explicit restore/post-process calls.
    """
    if not uses_legacy_quant_post_process(quantization_config):
        ray.get([engine.begin_weight_update.remote() for engine in rollout_engines])


def end_weight_update(rollout_engines: Sequence, quantization_config: dict | None) -> None:
    """Close the sessions opened by :func:`begin_weight_update`."""
    if not uses_legacy_quant_post_process(quantization_config):
        ray.get([engine.end_weight_update.remote() for engine in rollout_engines])
