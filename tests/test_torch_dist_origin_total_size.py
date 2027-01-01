"""CPU regression for total_size when backfilling origin HF tensors."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dist_cp
from safetensors.torch import save_file

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
def test_origin_backfill_total_size_counts_only_added_tensors(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    weight = torch.tensor([1.0, 2.0], dtype=torch.float32)
    dist_cp.save({"decoder.final_layernorm.weight": weight}, checkpoint_id=checkpoint)
    torch.save({"args": argparse.Namespace(vocab_size=3, q_lora_rank=None)}, checkpoint / "common.pt")

    origin = tmp_path / "origin"
    origin.mkdir()
    # The duplicate is already supplied by the converted checkpoint; only the
    # second tensor is backfilled from the origin model.
    save_file(
        {
            "model.norm.weight": torch.tensor([9.0], dtype=torch.float32),
            "model.extra.weight": torch.tensor([3.0, 4.0, 5.0], dtype=torch.float32),
        },
        origin / "model.safetensors",
    )

    output = tmp_path / "output"
    command = [
        sys.executable,
        str(ROOT / "tools" / "convert_torch_dist_to_hf.py"),
        "--model-name",
        "llama",
        "--input-dir",
        str(checkpoint),
        "--output-dir",
        str(output),
        "--origin-hf-dir",
        str(origin),
        "--add-missing-from-origin-hf",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr

    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == weight.nbytes + 3 * weight.element_size()
    assert set(index["weight_map"]) == {"model.norm.weight", "model.extra.weight"}
