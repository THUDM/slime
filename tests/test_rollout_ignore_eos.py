"""Unit tests for the rollout EOS handling option."""

import sys
from types import SimpleNamespace

import pytest

_installed_router = "sglang_router" in sys.modules
try:
    import sglang_router  # noqa: F401
except ImportError:
    sys.modules["sglang_router"] = SimpleNamespace(__version__="0.3.0")

from slime.rollout import sglang_rollout

if not _installed_router:
    sys.modules.pop("sglang_router", None)

NUM_GPUS = 0


@pytest.mark.parametrize("ignore_eos", [False, True, None])
def test_generate_state_passes_ignore_eos_to_sampling_params(monkeypatch, ignore_eos):
    args = SimpleNamespace(
        hf_checkpoint="test-model",
        sglang_server_concurrency=1,
        rollout_temperature=0.6,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_max_response_len=128,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        sglang_enable_deterministic_inference=False,
        sglang_dp_size=1,
    )
    if ignore_eos is not None:
        args.rollout_ignore_eos = ignore_eos

    monkeypatch.setattr(sglang_rollout, "load_tokenizer", lambda *args, **kwargs: object())
    monkeypatch.setattr(sglang_rollout, "load_processor", lambda *args, **kwargs: None)
    monkeypatch.setattr(sglang_rollout, "get_rollout_num_engines", lambda args: 1)
    # Bypass the process-wide singleton so this unit test remains isolated
    # from other tests that may initialize GenerateState.
    state = object.__new__(sglang_rollout.GenerateState)
    sglang_rollout.GenerateState.__init__(state, args)
    assert state.sampling_params["ignore_eos"] is (ignore_eos if ignore_eos is not None else False)
