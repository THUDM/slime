"""CPU regression for taking frozen tensors from the indexed HF checkpoint."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dist_cp
from safetensors.torch import load_file, save_file

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
@pytest.mark.parametrize("origin_layout", ["unindexed", "indexed", "single_with_stale_index"])
def test_serial_export_backfills_origin_weights(tmp_path, origin_layout):
    checkpoint = tmp_path / "checkpoint"
    trained = torch.tensor([1.0, 2.0])
    frozen = torch.tensor([3.0, 4.0])
    dist_cp.save({"decoder.final_layernorm.weight": trained}, checkpoint_id=checkpoint)
    torch.save({"args": argparse.Namespace(vocab_size=3, q_lora_rank=None)}, checkpoint / "common.pt")

    origin = tmp_path / "origin"
    origin.mkdir()
    stale = torch.zeros_like(frozen)
    if origin_layout == "indexed":
        save_file({"model.visual.weight": stale, "stale.weight": stale.clone()}, origin / "old.safetensors")
        save_file(
            {"model.norm.weight": stale, "model.visual.weight": frozen, "unlisted.weight": stale.clone()},
            origin / "model-00001-of-00001.safetensors",
        )
        (origin / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.norm.weight": "model-00001-of-00001.safetensors",
                        "model.visual.weight": "model-00001-of-00001.safetensors",
                    }
                }
            )
        )
    elif origin_layout == "single_with_stale_index":
        save_file({"model.norm.weight": stale, "model.visual.weight": frozen}, origin / "model.safetensors")
        save_file({"stale.weight": stale.clone()}, origin / "old.safetensors")
        (origin / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"stale.weight": "old.safetensors"}})
        )
    else:
        save_file({"model.norm.weight": stale, "model.visual.weight": frozen}, origin / "model.safetensors")

    output = tmp_path / "output"
    result = subprocess.run(
        [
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
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    weights = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(weights) == {"model.norm.weight", "model.visual.weight"}
    torch.testing.assert_close(load_file(output / weights["model.norm.weight"])["model.norm.weight"], trained)
    torch.testing.assert_close(load_file(output / weights["model.visual.weight"])["model.visual.weight"], frozen)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
