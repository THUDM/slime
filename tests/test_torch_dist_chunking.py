"""CPU regression for oversized tensors in torch_dist-to-HF export."""

import argparse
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


@pytest.mark.unit
@pytest.mark.parametrize("parallel", [False, True], ids=["serial", "parallel"])
@pytest.mark.parametrize("chunk_size", [4, 8], ids=["oversized", "exact-fit"])
def test_export_writes_only_indexed_shards(tmp_path, parallel, chunk_size):
    checkpoint = tmp_path / "checkpoint"
    weight = torch.tensor([1.0, 2.0], dtype=torch.float32)
    dist_cp.save({"decoder.final_layernorm.weight": weight}, checkpoint_id=checkpoint)
    torch.save({"args": argparse.Namespace(vocab_size=3, q_lora_rank=None)}, checkpoint / "common.pt")

    output = tmp_path / "output"
    script = "convert_torch_dist_to_hf_parallel.py" if parallel else "convert_torch_dist_to_hf.py"
    command = [
        sys.executable,
        str(ROOT / "tools" / script),
        "--model-name",
        "llama",
        "--input-dir",
        str(checkpoint),
        "--output-dir",
        str(output),
        "--chunk-size",
        str(chunk_size),
    ]
    if parallel:
        command.extend(["--load-max-workers", "1", "--save-max-workers", "1"])
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr

    index = json.loads((output / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    assert set(weight_map) == {"model.norm.weight"}
    assert {path.name for path in output.glob("*.safetensors")} == set(weight_map.values())
    assert index["metadata"]["total_size"] == weight.nbytes
    shard = load_file(output / weight_map["model.norm.weight"])
    assert torch.equal(shard["model.norm.weight"], weight)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
