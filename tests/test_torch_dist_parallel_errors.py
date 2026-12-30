"""CPU checks for parameter conversion errors in parallel checkpoint export."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dist_cp

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
@pytest.mark.parametrize("invalid", [False, True], ids=["valid", "invalid-parameter"])
def test_parallel_checkpoint_export_conversion_status(tmp_path, invalid):
    checkpoint = tmp_path / "checkpoint"
    weights = {"decoder.final_layernorm.weight": torch.tensor([1.0, 2.0])}
    unsupported = "decoder.unsupported.weight"
    if invalid:
        weights[unsupported] = torch.tensor([3.0])
    dist_cp.save(weights, checkpoint_id=checkpoint)
    torch.save({"args": argparse.Namespace(vocab_size=3, q_lora_rank=None)}, checkpoint / "common.pt")

    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "convert_torch_dist_to_hf_parallel.py"),
            "--model-name",
            "llama",
            "--input-dir",
            str(checkpoint),
            "--output-dir",
            str(output),
            "--load-max-workers",
            "1",
            "--save-max-workers",
            "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    index = output / "model.safetensors.index.json"
    log = result.stdout + result.stderr
    if invalid:
        assert result.returncode != 0, log
        assert "Failed to convert checkpoint parameter module.module." + unsupported in log
        assert not index.exists()
    else:
        assert result.returncode == 0, log
        assert set(json.loads(index.read_text())["weight_map"]) == {"model.norm.weight"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
