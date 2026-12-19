"""NCCL weight export, including the non-contiguous and reordered TP layouts."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

NUM_GPUS = 2


def _worker(rank, init_method):
    torch.cuda.set_device(rank)
    from slime.backends.megatron_utils.hf_to_megatron.common import _tensor_parallel_shard
    from slime.backends.megatron_utils.update_weight import common

    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=NUM_GPUS,
        timeout=timedelta(minutes=2),
    )
    try:
        mpu = SimpleNamespace(
            get_tensor_model_parallel_world_size=dist.get_world_size,
            get_tensor_model_parallel_group=lambda: dist.group.WORLD,
            get_expert_tensor_parallel_world_size=dist.get_world_size,
            get_expert_tensor_parallel_group=lambda: dist.group.WORLD,
        )
        with patch.object(common, "mpu", mpu):
            expected, inputs = [], []
            for name, dim, stride, sections in (
                ("linear_qkv.weight", 0, 1, None),
                ("linear_proj.weight", 1, 1, None),
                ("linear_fc1.weight", 0, 2, None),
                ("mlp.experts.linear_fc2.weight0", 0, 1, None),
                ("in_proj.weight", 0, 1, (4, 8, 4)),
                ("shared_experts.linear_fc1.weight", 0, 1, (16,)),
                ("norm.weight", None, 1, None),
            ):
                full = torch.arange(16 * 8, device="cuda", dtype=torch.bfloat16).view(16, 8)
                shard = _tensor_parallel_shard(
                    name,
                    full,
                    parallel_size=NUM_GPUS if dim is not None else 1,
                    parallel_rank=rank,
                    partition_dim=dim,
                    partition_stride=stride,
                    partition_sections=sections,
                )
                if name == "linear_proj.weight":
                    shard = shard.T.contiguous().T
                shard.tensor_model_parallel = dim is not None
                shard.partition_dim = dim
                shard.partition_stride = stride
                shard.partition_sections = sections
                inputs.append(
                    (
                        SimpleNamespace(name=name, attrs={"partition_sections": sections}),
                        shard,
                    )
                )
                expected.append(full)
            for gathered in (
                [common.all_gather_param(info.name, shard) for info, shard in inputs],
                common.all_gather_params_async(inputs),
            ):
                for actual, full, (info, _) in zip(gathered, expected, inputs, strict=True):
                    assert torch.equal(actual, full), info.name
                    assert actual.is_contiguous()
                    assert getattr(actual, "partition_sections", None) == info.attrs["partition_sections"]

            # One full receive buffer per matrix suffices for plain dimension-zero gathers.
            info, shard = inputs[0]
            shard = shard.new_ones((1024, 2048))
            shard.tensor_model_parallel = True
            shard.partition_dim = 0
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            result = common.all_gather_params_async([(info, shard)] * 4)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - baseline
            output_bytes = sum(t.numel() * t.element_size() for t in result)
            assert peak < 1.5 * output_bytes, (peak, output_bytes)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < NUM_GPUS or not dist.is_nccl_available(),
    reason="needs two NCCL GPUs",
)
def test_weight_export_tp2(tmp_path):
    pytest.importorskip("megatron.core")
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=NUM_GPUS, join=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
