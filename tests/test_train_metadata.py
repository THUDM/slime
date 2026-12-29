"""Per-sample train metadata survives conversion, DP transport and handoff."""

from types import SimpleNamespace

import pytest
import ray

from slime.data.batch_builder import BatchBuilder
from slime.data.transport import seal_rollout_store
from slime.utils.data import process_rollout_data
from slime.utils.types import Sample

NUM_GPUS = 0


def _builder(*, transport="object-store", dp_size=2, dynamic=False, rollout_data_dir=None):
    args = SimpleNamespace(
        rollout_data_transport=transport,
        rollout_data_dir=rollout_data_dir,
        rollout_queue_run_id="train-metadata-test",
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        reward_key=None,
        global_batch_size=4,
        micro_batch_size=2,
        use_dynamic_batch_size=dynamic,
        max_tokens_per_gpu=4,
        balance_data=False,
        balance_by_flops=False,
        use_score_centering=False,
        rollout_top_p=1.0,
    )
    builder = BatchBuilder(args)
    builder.train_parallel_config = {
        "dp_size": dp_size,
        "cp_size": 1,
        "vpp_size": 1,
        "microbatch_group_size_per_vp_stage": 1,
    }
    return builder


def _samples():
    return [
        Sample(
            index=i,
            rollout_id=i,
            tokens=[10 * i, 10 * i + 1],
            response_length=1,
            loss_mask=[1],
            reward=float(i),
            train_metadata={"sample_id": i, "loss_weight": i + 0.5},
        )
        for i in range(4)
    ]


def _apply_metadata_mode(samples, mode):
    if mode == "absent":
        for sample in samples:
            sample.train_metadata = None
    elif mode == "mixed":
        samples[0].train_metadata = None
        samples[2].train_metadata = None
    elif mode != "complete":
        raise ValueError(mode)


def _unwrap_ray(monkeypatch):
    monkeypatch.setattr(ray, "put", lambda value, **kwargs: value)
    monkeypatch.setattr(ray, "get", lambda value: value)


def test_builtin_convert_keeps_metadata_after_leading_none():
    samples = _samples()
    samples[0].train_metadata = None
    data = _builder(dp_size=1).convert(samples)
    assert data["metadata"] == [sample.train_metadata for sample in samples]
    assert data["metadata"][0] is None
    assert data["metadata"][1] == {"sample_id": 1, "loss_weight": 1.5}


def test_builtin_convert_omits_metadata_when_all_samples_lack_it():
    samples = _samples()
    _apply_metadata_mode(samples, "absent")
    assert "metadata" not in _builder(dp_size=1).convert(samples)


@pytest.mark.parametrize("transport", ["object-store", "nixl", "straw"])
@pytest.mark.parametrize("dp_size", [1, 2])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("metadata_mode", ["complete", "mixed", "absent"])
def test_train_metadata_is_partitioned_with_its_sample(
    monkeypatch, tmp_path, transport, dp_size, dynamic, metadata_mode
):
    _unwrap_ray(monkeypatch)
    builder = _builder(transport=transport, dp_size=dp_size, dynamic=dynamic, rollout_data_dir=str(tmp_path))
    samples = _samples()
    _apply_metadata_mode(samples, metadata_mode)
    expected = [sample.train_metadata for sample in samples]

    data = builder.convert(samples)
    refs = builder.split_by_dp(data)

    for dp_rank in range(dp_size):
        local = process_rollout_data(rollout_data_ref=refs, dp_rank=dp_rank, dp_size=dp_size)
        partition = local["partition"]
        assert [tokens.tolist() for tokens in local["tokens"]] == [samples[i].tokens for i in partition]
        if metadata_mode == "absent":
            assert "metadata" not in local
        else:
            assert local["metadata"] == [expected[i] for i in partition]
    if transport == "straw":
        seal_rollout_store(builder.args)


def _custom_convert(args, samples):
    return {
        "tokens": [sample.tokens for sample in samples],
        "response_lengths": [sample.response_length for sample in samples],
        "rewards": [sample.reward for sample in samples],
        "raw_reward": [sample.reward for sample in samples],
        "truncated": [0] * len(samples),
        "sample_indices": [sample.index for sample in samples],
        "rollout_ids": [sample.rollout_id for sample in samples],
        "loss_masks": [sample.loss_mask for sample in samples],
        "metadata": [{"custom": True, "sample_id": sample.index} if sample.index != 0 else None for sample in samples],
    }


@pytest.mark.parametrize("transport", ["object-store", "straw"])
def test_custom_convert_metadata_survives_dp_transport(monkeypatch, tmp_path, transport):
    _unwrap_ray(monkeypatch)
    builder = _builder(transport=transport, dp_size=2, rollout_data_dir=str(tmp_path))
    builder.custom_convert_samples_to_train_data_func = _custom_convert
    samples = _samples()
    data = builder.convert(samples)
    refs = builder.split_by_dp(data)

    for dp_rank in range(2):
        local = process_rollout_data(rollout_data_ref=refs, dp_rank=dp_rank, dp_size=2)
        assert local["metadata"] == [data["metadata"][i] for i in local["partition"]]
    if transport == "straw":
        seal_rollout_store(builder.args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
