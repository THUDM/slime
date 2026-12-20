import json

import pytest
from examples.geo3k_vlm_multi_turn.env_geo3k import Geo3kEnv

NUM_GPUS = 0


@pytest.mark.parametrize(
    ("payload", "should_end"),
    [
        ({"function": None}, True),
        ({"function": "calc_score"}, True),
        ({"name": 7, "arguments": {"answer": "42"}}, True),
        ({"name": "calc_score", "arguments": ["42"]}, False),
        ({"name": "calc_score", "arguments": "42"}, False),
        ({"function": {"name": "calc_score", "arguments": '[{"answer": "42"}]'}}, False),
        ({"name": "calc_score", "arguments": "{"}, True),
    ],
)
def test_malformed_tool_call_does_not_score(payload, should_end):
    env = Geo3kEnv(ground_truth="42", max_turns=3)
    _, done, info = env.step(f"<tool_call>{json.dumps(payload)}</tool_call>")

    assert not info["tool_executed"]
    assert done is should_end
    if not should_end:
        assert info["answer_missing"]
    assert env.tool_calls == []
    assert env.last_tool_score is None


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "calc_score", "arguments": {"answer": 42}},
        {"function": {"name": "calc_geo3k_reward", "arguments": '{"answer": "42"}'}},
    ],
)
def test_valid_tool_call_scores_answer(payload):
    env = Geo3kEnv(ground_truth="42", max_turns=3)
    _, done, info = env.step(f"<tool_call>{json.dumps(payload)}</tool_call>")

    assert not done
    assert info["tool_executed"]
    assert info["score"] == 1.0


def test_unsupported_tool_still_gets_feedback_with_non_object_arguments():
    env = Geo3kEnv(ground_truth="42", max_turns=3)
    obs, done, info = env.step('<tool_call>{"name":"other","arguments":[42]}</tool_call>')

    assert not done
    assert not info["tool_executed"]
    assert "not supported" in obs["obs_str"]
