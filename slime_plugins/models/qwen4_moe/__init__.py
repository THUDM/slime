__all__ = ["get_qwen4_moe_spec", "Qwen4MoeLayer"]


def __getattr__(name):
    # Keep ops/PLE importable on CPU-only hosts without Megatron.
    if name in __all__:
        from . import qwen4_moe

        return getattr(qwen4_moe, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
