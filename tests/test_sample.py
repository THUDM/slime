"""CPU unit tests for ``slime.utils.types.Sample``.

Pins two contracts that the rollout / training boundary depends on:

  1. ``to_dict`` / ``from_dict`` round-trip — Sample crosses Ray actor
     boundaries as a dict (especially in async / fully-async / partial-
     rollout paths). A silent field drop or enum corruption here means a
     sample loses its status / spec_info / prefix_cache_info on the way
     to the trainer with no crash signal.

  2. ``append_response_tokens`` finish_reason → Status enum mapping
     (length→TRUNCATED, abort→ABORTED, stop→COMPLETED). The match
     statement at types.py:176-182 is the only place sglang's
     finish_reason gets translated; a typo'd enum or removed case here
     would silently mis-tag every sample.
"""

from __future__ import annotations

import argparse
import base64
import struct

import pytest
import torch

from slime.rollout.streaming_utils import SGLangStreamAccumulator
from slime.utils.misc import decode_int32_meta_array
from slime.utils.types import Sample


NUM_GPUS = 0


# ---------------------------------------------------------------------------
# to_dict / from_dict round-trip
# ---------------------------------------------------------------------------


def _make_sample(**overrides) -> Sample:
    """Build a Sample with one non-default value per field-category so the
    round-trip test exercises every code path in to_dict/from_dict, not
    just the trivial defaults case."""
    base = dict(
        group_index=0,
        index=42,
        rollout_id=7,
        prompt="hello",
        tokens=[1, 2, 3],
        multimodal_inputs={"images": ["fake_url"]},
        response="world",
        response_length=5,
        label="42",
        reward=0.75,
        loss_mask=[1, 1, 0, 1, 1],
        weight_versions=["v1"],
        rollout_log_probs=[-0.1, -0.2],
        rollout_top_p_token_ids=[10, 11, 12, 20],
        rollout_top_p_token_offsets=[0, 3, 4],
        rollout_routed_experts=[[0, 1], [2, 3]],
        remove_sample=False,
        teacher_log_probs=[-0.3, -0.4],
        status=Sample.Status.COMPLETED,
        metadata={"rm_type": "math"},
        generate_function_path="some.module.fn",
        train_metadata={"loss_type": "policy_loss"},
        session_id="uuid-1234",
        non_generation_time=1.5,
    )
    base.update(overrides)
    return Sample(**base)


@pytest.mark.unit
def test_to_dict_serializes_status_as_string_value():
    """The ``status`` field is an enum on the dataclass; ``to_dict`` must
    flatten it to its string value so it survives JSON / pickle across
    Ray boundaries."""
    sample = _make_sample()
    d = sample.to_dict()
    assert d["status"] == "completed"  # not Sample.Status.COMPLETED
    assert isinstance(d["status"], str)


@pytest.mark.unit
def test_to_dict_flattens_spec_info_and_prefix_cache_info():
    """``spec_info`` and ``prefix_cache_info`` are nested dataclasses;
    to_dict converts each via its own to_dict (types.py:133-134)."""
    sample = _make_sample()
    sample.spec_info.spec_accept_token_num = 10
    sample.spec_info.spec_draft_token_num = 20
    sample.prefix_cache_info.cached_tokens = 5
    sample.prefix_cache_info.total_prompt_tokens = 50

    d = sample.to_dict()
    assert d["spec_info"] == {
        "spec_accept_token_num": 10,
        "spec_draft_token_num": 20,
        "spec_verify_ct": 0,
        "completion_token_num": 0,
    }
    assert d["prefix_cache_info"] == {"cached_tokens": 5, "total_prompt_tokens": 50}


@pytest.mark.unit
def test_round_trip_preserves_every_field():
    """Serialize → deserialize → compare. If any field gets silently
    dropped on either side, the new sample won't equal the old. Uses
    ``__dict__`` equality (not ``__eq__`` on the dataclass, which Sample
    doesn't define) so nested SpecInfo / PrefixCacheInfo also get
    compared structurally."""
    original = _make_sample()
    original.spec_info.spec_accept_token_num = 3
    original.prefix_cache_info.cached_tokens = 7

    restored = Sample.from_dict(original.to_dict())

    # Status came back as the enum, not the string value.
    assert restored.status is Sample.Status.COMPLETED
    # Nested infos round-tripped as the correct type.
    assert isinstance(restored.spec_info, Sample.SpecInfo)
    assert isinstance(restored.prefix_cache_info, Sample.PrefixCacheInfo)
    assert restored.spec_info.spec_accept_token_num == 3
    assert restored.prefix_cache_info.cached_tokens == 7

    # All non-nested fields preserved.
    for field in (
        "group_index",
        "index",
        "rollout_id",
        "prompt",
        "tokens",
        "multimodal_inputs",
        "response",
        "response_length",
        "label",
        "reward",
        "loss_mask",
        "weight_versions",
        "rollout_log_probs",
        "rollout_top_p_token_ids",
        "rollout_top_p_token_offsets",
        "rollout_routed_experts",
        "remove_sample",
        "teacher_log_probs",
        "metadata",
        "generate_function_path",
        "train_metadata",
        "session_id",
        "non_generation_time",
    ):
        assert getattr(restored, field) == getattr(original, field), f"field {field} drifted"


@pytest.mark.unit
def test_from_dict_preserves_unknown_fields_as_attributes():
    """``from_dict`` keeps unknown keys as attributes (types.py:148-150),
    not as dataclass fields. This is what lets newer rollout code stash
    extra metadata that older trainers will simply ignore — a back-compat
    contract worth pinning."""
    d = _make_sample().to_dict()
    d["future_extension"] = "carried through"

    restored = Sample.from_dict(d)
    assert restored.future_extension == "carried through"  # type: ignore[attr-defined]


@pytest.mark.unit
def test_round_trip_through_default_constructed_sample():
    """A bare Sample (only defaults) must also round-trip — this is the
    common case for a freshly-spawned rollout. Catches regressions where
    ``from_dict`` requires a key that ``to_dict`` doesn't always emit."""
    original = Sample()
    restored = Sample.from_dict(original.to_dict())
    assert restored.status is Sample.Status.PENDING
    assert restored.tokens == []
    assert restored.metadata == {}


# ---------------------------------------------------------------------------
# append_response_tokens — finish_reason → Status mapping
# ---------------------------------------------------------------------------


def _make_args(speculative: bool = False) -> argparse.Namespace:
    """``append_response_tokens`` only consults ``args.sglang_speculative_algorithm``
    — minimal stub is enough."""
    return argparse.Namespace(sglang_speculative_algorithm=speculative)


@pytest.mark.unit
@pytest.mark.parametrize(
    "finish_reason,expected_status",
    [
        ("length", Sample.Status.TRUNCATED),
        ("abort", Sample.Status.ABORTED),
        ("stop", Sample.Status.COMPLETED),
    ],
)
def test_status_mapping_for_each_finish_reason(finish_reason, expected_status):
    """The match statement at types.py:176-182 is the one place sglang's
    finish_reason ever gets translated. Each branch must hit the right
    enum; a typo in the enum name would crash later in unrelated places."""
    sample = Sample()
    sample.append_response_tokens(
        _make_args(),
        tokens=[],
        trainable=True,
        meta_info={"finish_reason": {"type": finish_reason}},
    )
    assert sample.status is expected_status


@pytest.mark.unit
def test_unknown_finish_reason_leaves_status_unchanged():
    """No ``case`` matches → status stays at whatever it was. Pins the
    "no default clause means no-op" behavior so a future refactor adding
    a default doesn't silently break this contract."""
    sample = Sample()
    sample.status = Sample.Status.PENDING
    sample.append_response_tokens(
        _make_args(),
        tokens=[],
        trainable=True,
        meta_info={"finish_reason": {"type": "something_new"}},
    )
    assert sample.status is Sample.Status.PENDING


@pytest.mark.unit
def test_weight_version_is_not_appended_for_zero_token_segment():
    """A terminal metadata-only update must not make an old sample look fresh."""
    sample = Sample()
    sample.weight_versions = ["v1"]
    sample.append_response_tokens(
        _make_args(),
        tokens=[],
        trainable=True,
        meta_info={
            "finish_reason": {"type": "stop"},
            "weight_version": "v2",
        },
    )
    assert sample.weight_versions == ["v1"]


@pytest.mark.unit
def test_prefix_cache_info_is_accumulated_across_calls():
    """Every call to append_response_tokens with terminal metadata adds to prefix_cache_info
    (types.py:171). Multi-turn rollouts call this once per turn — the
    counts must accumulate, not overwrite."""
    sample = Sample()
    for prompt_tokens, cached_tokens in [(100, 0), (200, 50)]:
        sample.append_response_tokens(
            _make_args(),
            tokens=[],
            trainable=True,
            meta_info={
                "finish_reason": {"type": "stop"},
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
            },
        )
    assert sample.prefix_cache_info.cached_tokens == 50  # 0 + 50
    assert sample.prefix_cache_info.total_prompt_tokens == 300  # 100 + 200


@pytest.mark.unit
def test_spec_info_only_updated_when_speculative_enabled():
    """``spec_info.add`` is gated on ``args.sglang_speculative_algorithm``
    (types.py:166-168). Without the flag, spec stats stay at zero even
    if sglang sends them."""
    meta_info = {
        "finish_reason": {"type": "stop"},
        "spec_accept_token_num": 7,
        "spec_draft_token_num": 10,
    }

    no_spec = Sample()
    no_spec.append_response_tokens(_make_args(speculative=False), tokens=[], trainable=True, meta_info=meta_info)
    assert no_spec.spec_info.spec_accept_token_num == 0

    with_spec = Sample()
    with_spec.append_response_tokens(_make_args(speculative=True), tokens=[], trainable=True, meta_info=meta_info)
    assert with_spec.spec_info.spec_accept_token_num == 7
    assert with_spec.spec_info.spec_draft_token_num == 10


def _b64_int32(values: list[int]) -> str:
    return base64.b64encode(struct.pack(f"<{len(values)}i", *values)).decode("ascii")


@pytest.mark.unit
@pytest.mark.parametrize("payload", ["", b"", bytearray(), memoryview(b"")])
def test_decode_int32_meta_array_handles_empty_binary_buffers(payload):
    decoded = decode_int32_meta_array({"top_p_token_ids": payload}, "top_p_token_ids")

    assert torch.is_tensor(decoded)
    assert decoded.dtype == torch.int32
    assert decoded.shape == (0,)


@pytest.mark.unit
def test_decode_int32_meta_array_falls_back_when_primary_key_is_none():
    decoded = decode_int32_meta_array(
        {
            "top_p_token_ids": None,
            "top_p_kept_token_ids": _b64_int32([10, 11]),
        },
        ("top_p_token_ids", "top_p_kept_token_ids"),
    )

    assert torch.is_tensor(decoded)
    torch.testing.assert_close(decoded, torch.tensor([10, 11], dtype=torch.int32))


@pytest.mark.unit
def test_stream_accumulator_accepts_zero_token_chunk_with_empty_top_p_buffer():
    accumulator = SGLangStreamAccumulator(output_mode="incremental")
    accumulator.add(
        {
            "text": "a",
            "meta_info": {
                "output_token_logprobs": [[-0.1, 11, None]],
                "output_token_logprobs_length": 1,
                "top_p_token_ids": _b64_int32([11]),
                "top_p_token_offsets": _b64_int32([0, 1]),
            },
        }
    )

    update = accumulator.add(
        {
            "text": "",
            "meta_info": {
                "output_token_logprobs": [],
                "output_token_logprobs_length": 1,
                "top_p_token_ids": _b64_int32([]),
                "top_p_token_offsets": _b64_int32([0]),
            },
        }
    )

    assert update.replace_call_state is False
    assert update.tokens == []
    assert accumulator.tokens == [11]


@pytest.mark.unit
def test_append_response_tokens_uses_top_p_fallback_keys_when_primary_keys_are_none():
    sample = Sample(tokens=[0])
    sample.append_response_tokens(
        _make_args(),
        tokens=[10],
        log_probs=[-0.1],
        trainable=True,
        meta_info={
            "top_p_token_ids": None,
            "top_p_kept_token_ids": _b64_int32([10, 11]),
            "top_p_token_offsets": None,
            "top_p_kept_token_offsets": _b64_int32([0, 2]),
            "finish_reason": {"type": "stop"},
        },
    )

    torch.testing.assert_close(sample.rollout_top_p_token_ids, torch.tensor([10, 11], dtype=torch.int32))
    torch.testing.assert_close(sample.rollout_top_p_token_offsets, torch.tensor([0, 2], dtype=torch.int32))


@pytest.mark.unit
def test_append_response_tokens_handles_empty_base64_routed_experts_when_no_rows_expected():
    sample = Sample(tokens=[101])
    args = argparse.Namespace(sglang_speculative_algorithm=False, num_layers=2, moe_router_topk=2)

    sample.append_response_tokens(
        args,
        tokens=[],
        trainable=True,
        meta_info={
            "routed_experts": _b64_int32([]),
            "finish_reason": {"type": "abort"},
        },
    )

    assert sample.rollout_routed_experts.shape == (0, 2, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
