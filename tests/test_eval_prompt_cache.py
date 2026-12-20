import asyncio
from types import SimpleNamespace

import pytest

from slime.rollout import sglang_rollout
from slime.utils.eval_config import EvalDatasetConfig

NUM_GPUS = 0


@pytest.mark.parametrize("limits", [(1, None), (None, 1), (1, 2), (2, 1)])
def test_eval_prompt_cache_respects_length_filter(tmp_path, monkeypatch, limits):
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"text":"a"}\n{"text":"ab"}\n')
    config = EvalDatasetConfig(name="test", path=str(path), input_key="text", n_samples_per_eval_prompt=1)
    args = SimpleNamespace(
        group_rm=False,
        hf_checkpoint="test",
        multimodal_keys=None,
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        eval_reward_key=None,
        reward_key=None,
    )
    loads = []

    def load_tokenizer(*args, **kwargs):
        loads.append(True)
        return lambda prompts, **kwargs: {"input_ids": [list(p) for p in prompts]}

    async def generate(args, sample, **kwargs):
        sample.response = "ok"
        sample.reward = 1
        return sample

    monkeypatch.setattr(sglang_rollout, "EVAL_PROMPT_DATASET", {})
    monkeypatch.setattr(sglang_rollout, "load_tokenizer", load_tokenizer)
    monkeypatch.setattr(sglang_rollout, "load_processor", lambda *a, **kw: None)
    monkeypatch.setattr(sglang_rollout, "generate_and_rm", generate)

    for rollout_id, limit in enumerate((*limits, limits[0])):
        args.eval_max_prompt_len = limit
        output = asyncio.run(sglang_rollout.eval_rollout_single_dataset(args, rollout_id, config))
        assert [s.prompt for s in output["test"]["samples"]] == ["a", "ab"][:limit]

    assert len(loads) == 2
