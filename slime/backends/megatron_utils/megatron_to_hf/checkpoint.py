import io
from pathlib import Path

import torch
import torch.distributed.checkpoint as dist_cp


def load_megatron_args(input_dir, storage_reader):
    """Read conversion arguments from legacy or DCP-native common state."""
    common_path = Path(input_dir) / "common.pt"
    if common_path.is_file():
        return torch.load(common_path, weights_only=False)["args"]

    # With DCP-native common state, MCore writes one ShardedObject containing
    # the common dictionary rather than a standalone common.pt file.
    key = "common_state/shard_0_1"
    metadata = storage_reader.read_metadata().state_dict_metadata
    if key not in metadata:
        raise FileNotFoundError(f"Checkpoint has neither {common_path} nor DCP key {key}")

    state = {key: io.BytesIO()}
    dist_cp.state_dict_loader._load_state_dict(state, storage_reader=storage_reader, no_dist=True)
    common_state = state[key]
    if isinstance(common_state, io.BytesIO):
        common_state.seek(0)
        common_state = torch.load(common_state, weights_only=False)
    return common_state[0]["args"]
