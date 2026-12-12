"""Requests that go through the router must carry the normal API key (the router forwards it to the workers)."""

import asyncio
import sys
import types
from types import SimpleNamespace

import _cp_dist_helpers  # noqa: F401
import pytest
from test_score_centering import args, meta

from slime.utils.types import Sample

NUM_GPUS = 0

K = "router-normal-key"


@pytest.fixture(autouse=True)
def no_gpu_server_imports(monkeypatch):
    deployment = types.ModuleType("slime.backends.sglang_utils.deployment")
    deployment.start_rollout_servers = lambda *args: None
    monkeypatch.setitem(sys.modules, deployment.__name__, deployment)
    if "sglang_router" not in sys.modules:
        monkeypatch.setitem(sys.modules, "sglang_router", SimpleNamespace(__version__="0.3.0"))


def _generate_headers(monkeypatch, **overrides):
    from slime.rollout import sglang_rollout as rollout

    a = args(sglang_router_ip="localhost", sglang_router_port=1234, use_rollout_routing_replay=False, ci_test=False)
    for name, value in overrides.items():
        setattr(a, name, value)
    monkeypatch.setattr(rollout, "GenerateState", lambda _: SimpleNamespace(tokenizer=None, processor=None))
    monkeypatch.setattr(rollout, "_prepare_prompt_ids", lambda *_: [9])
    captured = []

    async def post(url, payload, **kwargs):
        captured.append((url, kwargs))
        info = meta()
        info["output_token_logprobs"] = [[-0.5, 3, None]]
        info["finish_reason"] = {"type": "stop"}
        return {"text": "x", "meta_info": info}

    monkeypatch.setattr(rollout, "post", post)
    asyncio.run(rollout.generate(a, Sample(prompt="test"), {"max_new_tokens": 8}))
    url, kwargs = captured[0]
    assert url == "http://localhost:1234/generate"
    return kwargs["headers"]


def test_generate_sends_the_normal_key_to_the_router(monkeypatch):
    assert _generate_headers(monkeypatch, sglang_api_key=K) == {"Authorization": f"Bearer {K}"}


def test_generate_sends_no_header_when_no_key_is_configured(monkeypatch):
    assert _generate_headers(monkeypatch) is None


def test_generate_keeps_the_routing_key_next_to_the_authorization(monkeypatch):
    from slime.rollout import sglang_rollout as rollout

    a = args(
        sglang_router_ip="localhost",
        sglang_router_port=1234,
        use_rollout_routing_replay=False,
        ci_test=False,
        sglang_api_key=K,
        router_policy="consistent_hashing",
    )
    monkeypatch.setattr(rollout, "GenerateState", lambda _: SimpleNamespace(tokenizer=None, processor=None))
    monkeypatch.setattr(rollout, "_prepare_prompt_ids", lambda *_: [9])
    seen = []

    async def post(url, payload, **kwargs):
        seen.append(kwargs["headers"])
        info = meta()
        info["output_token_logprobs"] = [[-0.5, 3, None]]
        info["finish_reason"] = {"type": "stop"}
        return {"text": "x", "meta_info": info}

    monkeypatch.setattr(rollout, "post", post)
    sample = Sample(prompt="test")
    sample.session_id = "session-1"
    asyncio.run(rollout.generate(a, sample, {"max_new_tokens": 8}))
    assert seen == [{"Authorization": f"Bearer {K}", "X-SMG-Routing-Key": "session-1"}]
