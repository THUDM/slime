import asyncio
from types import SimpleNamespace

import pytest
from examples.multi_agent import agent_system

from slime.utils.types import Sample

NUM_GPUS = 0


@pytest.mark.parametrize("reverse_completion", [False, True])
@pytest.mark.parametrize(("choice", "expected"), [(1, 0), (2, 1.2), (3, 0)])
def test_selector_uses_reward_of_chosen_rewrite(monkeypatch, choice, expected, reverse_completion):
    args = SimpleNamespace(
        num_parallel=2,
        tokenizer=lambda *a, **kw: {"input_ids": [1]},
        sampling_params={"max_new_tokens": 10},
        sglang_router_ip="localhost",
        sglang_router_port=1234,
        rollout_max_context_len=100,
        custom_rm_path=None,
        rm_type="deepscaler",
        correct_reward_weight=1.2,
        incorrect_reward_weight=0.8,
    )
    # The second solution is also a substring of the first, which ends with a different answer.
    outputs = iter(["initial", "initial", r"\boxed{42} then \boxed{7}", r"\boxed{42}", f"Judgment: {choice}"])

    async def post(url, payload):
        output = next(outputs)
        if reverse_completion and "then" in output:
            await asyncio.sleep(0)
        return {
            "text": "reasoning</think>" + output,
            "meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [(-0.5, 2)]},
        }

    monkeypatch.setattr(agent_system, "post", post)
    sample = Sample(index=5, prompt="What is 6 times 7?", label="42")
    samples = asyncio.run(agent_system.run_agent_system(args, sample))

    assert samples[-1].response_content == f"Judgment: {choice}"
    assert samples[-1].reward == expected
    assert all(s.rollout_id == 5 for s in samples)
