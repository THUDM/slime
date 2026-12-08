"""Intel XPU accelerator implementation.

``torch.xpu`` ships with upstream PyTorch builds for Intel GPUs, so no extra
runtime import is needed. Collectives use the ``xccl`` process-group backend
(oneCCL) exposed by PyTorch.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from .torch_accelerator import TorchAccelerator

# Ray exports ONEAPI_DEVICE_SELECTOR for Intel GPUs; ZE_AFFINITY_MASK is the
# lower-level Level Zero mask that users commonly set by hand.
_VISIBILITY_ENVS = ("ONEAPI_DEVICE_SELECTOR", "ZE_AFFINITY_MASK")


def xpu_module() -> Any:
    return getattr(torch, "xpu", None)


def is_xpu_available() -> bool:
    module = xpu_module()
    checker = getattr(module, "is_available", None)
    try:
        return bool(module is not None and checker is not None and checker() and module.device_count() > 0)
    except (ImportError, RuntimeError):
        return False


def _parse_visible_ids(env_name: str, value: str) -> list[str]:
    if env_name == "ONEAPI_DEVICE_SELECTOR":
        # e.g. "level_zero:0,1" or "level_zero:0,1;opencl:*". Only the
        # level_zero (or wildcard) backend selects the devices torch.xpu sees.
        for term in value.split(";"):
            backend, _, devices = term.partition(":")
            if backend.strip().lower() in {"level_zero", "*"} and devices:
                value = devices
                break
        else:
            return []
    ids = [item.strip() for item in value.split(",") if item.strip()]
    return [] if "*" in ids else ids


class XPUAccelerator(TorchAccelerator):
    name = "xpu"
    device_type = "xpu"
    communication_backend_name = "xccl"

    @property
    def visible_devices_env(self) -> str:
        for env_name in _VISIBILITY_ENVS:
            if os.environ.get(env_name):
                return env_name
        return "ONEAPI_DEVICE_SELECTOR"

    def _module(self) -> Any:
        module = xpu_module()
        if module is None:
            raise RuntimeError("Intel XPU backend requires a PyTorch build that exposes torch.xpu")
        return module

    def is_available(self) -> bool:
        return is_xpu_available()

    def resolve_visible_device_id(self, physical_device_id: int | float | str) -> int:
        raw_value = str(physical_device_id).strip()
        env_name = self.visible_devices_env
        visible = os.environ.get(env_name, "")
        ids = _parse_visible_ids(env_name, visible)
        if not ids:
            return int(float(raw_value))
        if raw_value in ids:
            return ids.index(raw_value)
        try:
            value = int(float(raw_value))
        except ValueError:
            value = None
        if value is not None and str(value) in ids:
            return ids.index(str(value))
        if value is not None and 0 <= value < len(ids):
            return value
        raise RuntimeError(
            f"Device id {raw_value} is not valid under {env_name}={visible}. "
            f"Expected one of {ids} (physical) or 0..{len(ids) - 1} (local)."
        )

    def supports(self, capability: str) -> bool:
        if capability in {"cuda_int4_extension", "nvml_affinity", "sglang_fp8_utils", "strict_fp32_logits"}:
            return False
        if capability == "triton_kernels":
            # Intel XPU Triton backend ships with PyTorch XPU wheels.
            try:
                import triton  # noqa: F401
            except ImportError:
                return False
            return True
        if capability == "requires_cpu_initialization":
            return False
        if capability == "bf16":
            checker = getattr(self._module(), "is_bf16_supported", None)
            return bool(checker and checker())
        return super().supports(capability)
