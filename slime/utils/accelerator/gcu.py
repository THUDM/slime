"""GCU (Enflame) accelerator implementation.

``torch_gcu`` exposes Enflame GCU devices through the ``torch.cuda``
namespace, so this backend subclasses :class:`CUDAAccelerator` and only
overrides what actually differs from an NVIDIA host:

* collectives run over ECCL instead of NCCL;
* NVML based affinity and topology queries are not available;
* CUDA-only optional kernels (Triton kernels, int4 / fp8 helper
  extensions, strict fp32 logits) are not implemented by this stack.

Because the runtime is imported lazily, a CUDA host without ``torch_gcu``
installed keeps selecting the CUDA backend.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
import torch

from .cuda import CUDAAccelerator

logger = logging.getLogger(__name__)

_RUNTIME_MODULE = "torch_gcu"

_RUNTIME_IMPORTED = False
_RUNTIME_CHECKED = False

# CUDA-only optional capabilities that the GCU software stack does not provide.
_UNSUPPORTED_CAPABILITIES = frozenset(
    {"cuda_int4_extension", "sglang_fp8_utils", "strict_fp32_logits", "triton_kernels"}
)


def _import_torch_gcu() -> bool:
    """Import ``torch_gcu`` once. Returns True when the runtime is importable."""
    global _RUNTIME_IMPORTED
    try:
        importlib.import_module(_RUNTIME_MODULE)
    except ImportError:
        return False
    except Exception:  # pragma: no cover - broken installations are reported once
        logger.warning("torch_gcu is installed but failed to import", exc_info=True)
        return False
    _RUNTIME_IMPORTED = True
    return True


def _runtime_spec_found() -> bool:
    try:
        return importlib.util.find_spec(_RUNTIME_MODULE) is not None
    except (ImportError, ValueError):
        return False


def _try_import_torch_gcu() -> bool:
    """Bootstrap the runtime at most once."""
    global _RUNTIME_CHECKED
    if _RUNTIME_CHECKED:
        return _RUNTIME_IMPORTED
    _RUNTIME_CHECKED = True
    return _import_torch_gcu()


def is_gcu_environment() -> bool:
    """Cheap check for a GCU runtime, used to skip the backend in auto detection."""
    configured = os.environ.get("SLIME_ACCELERATOR", "").lower()
    if configured and configured != "auto":
        return configured == "gcu"
    return _RUNTIME_MODULE in sys.modules or _runtime_spec_found()


def _is_gcu_device(index: int = 0) -> bool:
    """Detect GCU hardware from device properties instead of package names."""
    try:
        properties = torch.cuda.get_device_properties(index)
    except (RuntimeError, AssertionError, ValueError):
        return False
    if getattr(properties, "sip_count", None) is not None:
        return True
    return "GCU" in str(getattr(properties, "name", "")).upper()


def bootstrap_torch_gcu() -> bool:
    """Import the GCU runtime once, for an already selected GCU backend."""
    return _try_import_torch_gcu()


def is_gcu_available() -> bool:
    if not is_gcu_environment():
        return False
    if not _try_import_torch_gcu():
        return False
    try:
        if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
            return False
    except (RuntimeError, AssertionError):
        return False
    return _is_gcu_device(0)


class GCUAccelerator(CUDAAccelerator):
    """Enflame GCU backend, sharing the CUDA device namespace."""

    name = "gcu"
    device_type = "cuda"
    communication_backend_name = "eccl"

    def post_import_torch(self) -> None:
        # torch_gcu patches torch.cuda on import; make sure it ran before use.
        _try_import_torch_gcu()

    def is_available(self) -> bool:
        return is_gcu_available()

    def weight_update_backend(self, default: str = "nccl") -> str:
        # Colocated weight transfer between actor and rollout shares tensors
        # over a process group, which is ECCL on GCU.
        if default.lower() == "nccl":
            return "eccl"
        return default

    def supports(self, capability: str) -> bool:
        if capability == "nvml_affinity":
            # No NVML on GCU; affinity must stay disabled.
            return False
        if capability in _UNSUPPORTED_CAPABILITIES:
            return False
        if capability == "requires_cpu_initialization":
            return False
        if capability == "bf16":
            checker = getattr(torch.cuda, "is_bf16_supported", None)
            try:
                return bool(checker()) if checker is not None else True
            except (RuntimeError, AssertionError):
                return True
        return super().supports(capability)
