"""CPU unit tests for ``slime.utils.eval_config.build_eval_dataset_configs``.

The documented contract (examples/eval_multi_task/README.md) is that
``eval.defaults`` "defines inference parameters shared by every dataset entry.
Override them inside an individual dataset block if needed." — i.e. resolution
is dataset entry > defaults > args, for every ``EvalDatasetConfig`` field.

Historically only the fields listed in the two spec tables flowed through
``defaults``; everything else (``rm_type``, ``repetition_penalty``,
``app_service``, ...) was silently dropped, and a typo'd key in ``defaults``
was silently accepted while the same typo in a dataset entry raised. These
tests pin the full contract, including the ``stop`` / ``stop_token_ids`` /
``min_new_tokens`` fields that lost their resolution in the #1005 refactor.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from slime.utils.eval_config import build_eval_dataset_configs


NUM_GPUS = 0


def _args(**overrides):
    values = dict(
        rollout_temperature=0.8,
        rollout_top_p=1.0,
        rollout_stop=["</train_stop>"],
        rollout_stop_token_ids=[7],
        eval_min_new_tokens=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.unit
def test_non_spec_defaults_reach_every_dataset():
    datasets = build_eval_dataset_configs(
        _args(),
        [{"name": "aime", "path": "/d/aime.jsonl"}, {"name": "gpqa", "path": "/d/gpqa.jsonl"}],
        defaults={"rm_type": "deepscaler", "repetition_penalty": 1.05, "eval_task_timeout": 120},
    )

    for dataset in datasets:
        assert dataset.rm_type == "deepscaler"
        assert dataset.repetition_penalty == 1.05
        assert dataset.eval_task_timeout == 120


@pytest.mark.unit
def test_dataset_entry_overrides_default():
    datasets = build_eval_dataset_configs(
        _args(),
        [
            {"name": "aime", "path": "/d/aime.jsonl", "rm_type": "math", "temperature": 0.2},
            {"name": "gpqa", "path": "/d/gpqa.jsonl"},
        ],
        defaults={"rm_type": "deepscaler", "temperature": 0.7},
    )

    assert datasets[0].rm_type == "math"
    assert datasets[0].temperature == 0.2
    assert datasets[1].rm_type == "deepscaler"
    assert datasets[1].temperature == 0.7


@pytest.mark.unit
def test_stop_fields_resolve_dataset_then_default_then_args():
    datasets = build_eval_dataset_configs(
        _args(eval_min_new_tokens=4),
        [
            {"name": "a", "path": "/d/a.jsonl", "stop": ["</answer>"], "min_new_tokens": 8},
            {"name": "b", "path": "/d/b.jsonl"},
            {"name": "c", "path": "/d/c.jsonl"},
        ],
        defaults={"stop_token_ids": [11, 12]},
    )

    # dataset entry wins
    assert datasets[0].stop == ["</answer>"]
    assert datasets[0].min_new_tokens == 8
    # eval.defaults fills in
    assert datasets[1].stop_token_ids == [11, 12]
    # args are the last fallback
    assert datasets[1].stop == ["</train_stop>"]
    assert datasets[2].stop_token_ids == [11, 12]
    assert datasets[2].min_new_tokens == 4


@pytest.mark.unit
def test_unknown_default_key_raises():
    with pytest.raises(ValueError, match="temperture"):
        build_eval_dataset_configs(
            _args(),
            [{"name": "aime", "path": "/d/aime.jsonl"}],
            defaults={"temperture": 0.7},
        )


@pytest.mark.unit
def test_spec_fields_still_fall_back_to_args():
    datasets = build_eval_dataset_configs(
        _args(rollout_temperature=0.9),
        [{"name": "aime", "path": "/d/aime.jsonl"}],
        defaults={},
    )

    assert datasets[0].temperature == 0.9


@pytest.mark.parametrize("deterministic", [False, True])
def test_eval_samples_do_not_share_mutable_sampling_params(monkeypatch, deterministic):
    import asyncio

    from slime.rollout import sglang_rollout
    from slime.utils.eval_config import EvalDatasetConfig
    from slime.utils.types import Sample

    args = _args(
        group_rm=False,
        hf_checkpoint="stub",
        multimodal_keys=None,
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
        rollout_skip_special_tokens=True,
        eval_reward_key=None,
        reward_key=None,
        sglang_enable_deterministic_inference=deterministic,
        rollout_seed=10,
    )
    cfg = EvalDatasetConfig(name="test", path="unused", n_samples_per_eval_prompt=2, max_response_len=16)
    cache_key = cfg.cache_key + ("stub", False, None, None)
    dataset = SimpleNamespace(samples=[Sample(prompt="first"), Sample(prompt="second")])
    monkeypatch.setattr(sglang_rollout, "EVAL_PROMPT_DATASET", {cache_key: dataset})

    async def generate(args, sample, sampling_params, evaluation):
        # A multi-turn generator consumes its budget and extends the stop lists.
        sampling_params["max_new_tokens"] -= 1
        sampling_params["stop"].append(str(sample.index))
        sampling_params["stop_token_ids"].append(sample.index)
        await asyncio.sleep(0)
        sample.metadata["params"] = sampling_params
        sample.reward = 1.0
        return sample

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", generate)
    result = asyncio.run(sglang_rollout.eval_rollout_single_dataset(args, 0, cfg))
    assert len(result["test"]["samples"]) == 4
    for sample in result["test"]["samples"]:
        params = sample.metadata["params"]
        assert params["max_new_tokens"] == 15
        assert params["stop"] == ["</train_stop>", str(sample.index)]
        assert params["stop_token_ids"] == [7, sample.index]
        assert params.get("sampling_seed") == (10 + sample.index % 2 if deterministic else None)
    assert args.rollout_stop == ["</train_stop>"]
    assert args.rollout_stop_token_ids == [7]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
