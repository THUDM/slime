"""CPU regression for legacy and DCP-native Megatron common state."""

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dist_cp
from safetensors.torch import load_file

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


class _MCoreCompatibleSavePlanner(dist_cp.DefaultSavePlanner):
    def transform_object(self, write_item, obj):
        # MCoreSavePlanner writes already-serialized ShardedObjects directly.
        if isinstance(obj, io.BytesIO):
            return obj
        return super().transform_object(write_item, obj)


def _make_checkpoint(path, common_format):
    args = argparse.Namespace(vocab_size=3, q_lora_rank=None)
    state = {"decoder.final_layernorm.weight": torch.tensor([1.0, 2.0])}
    if common_format in ("native", "wrapped"):
        # Megatron Core serializes each ShardedObject shard as a list in
        # a BytesIO object and stores common_state/shard_0_1 in DCP.
        payload = io.BytesIO()
        torch.save([{"args": args}], payload)
        payload.seek(0)
        state["common_state/shard_0_1"] = payload
    # The default DCP planner wraps the serialized object in another torch.save.
    # Exercise both that form and MCore's direct BytesIO write.
    planner = _MCoreCompatibleSavePlanner(flatten_state_dict=False) if common_format == "native" else None
    dist_cp.save(state, checkpoint_id=path, planner=planner)
    if common_format == "legacy":
        torch.save({"args": args}, path / "common.pt")


@pytest.mark.unit
@pytest.mark.parametrize("common_format", ["legacy", "native", "wrapped"])
@pytest.mark.parametrize("parallel", [False, True])
def test_export_common_state_formats(tmp_path, common_format, parallel):
    checkpoint = tmp_path / "checkpoint"
    _make_checkpoint(checkpoint, common_format)
    output = tmp_path / "output"
    filename = "convert_torch_dist_to_hf_parallel.py" if parallel else "convert_torch_dist_to_hf.py"
    command = [
        sys.executable,
        str(ROOT / "tools" / filename),
        "--model-name",
        "llama",
        "--input-dir",
        str(checkpoint),
        "--output-dir",
        str(output),
    ]
    if parallel:
        command.extend(["--load-max-workers", "1", "--save-max-workers", "1"])
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {"model.norm.weight"}
    shard = load_file(output / index["weight_map"]["model.norm.weight"])
    torch.testing.assert_close(shard["model.norm.weight"], torch.tensor([1.0, 2.0]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
