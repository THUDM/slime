"""Stand-in for the trainer, for testing a NIXL receiver without running slime.

Packs every tensor of an HF checkpoint into one NIXL-registered host buffer and writes
an index JSON in the format UpdateWeightFromNixl publishes. It then keeps the process
(and the registered memory) alive so receivers can READ it:

    python selftest_publisher.py /models/Qwen3-0.6B /shared/nixl/v1.json 1 --align 256
    curl -X POST localhost:30100/nixl_update -d '{"version": 1, "meta_path": "/shared/nixl/v1.json"}'
"""

import argparse
import base64
import glob
import json
import os
import time
import zlib

import torch
from nixl._api import nixl_agent, nixl_agent_config
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("index_path")
    p.add_argument("version", type=int)
    p.add_argument(
        "--align", type=int, default=1, help="256 mimics the trainer's aligned buckets (gaps between tensors)"
    )
    p.add_argument("--crc", action="store_true", help="add crc32 (forces the receiver's copy path)")
    p.add_argument("--hold", type=int, default=600, help="seconds to keep the buffer registered")
    a = p.parse_args()

    sd = {}
    for f in sorted(glob.glob(os.path.join(a.model_dir, "*.safetensors"))):
        sd.update(load_file(f))
    up = lambda x: (x + a.align - 1) // a.align * a.align  # noqa: E731
    total = sum(up(t.numel() * t.element_size()) for t in sd.values())
    buf = torch.zeros(total, dtype=torch.uint8)
    tensors, off = [], 0
    for k, t in sd.items():
        n = t.numel() * t.element_size()
        buf[off : off + n].copy_(t.contiguous().view(-1).view(torch.uint8))
        tensors.append(
            {
                "name": k,
                "dtype": str(t.dtype).removeprefix("torch."),
                "shape": list(t.shape),
                "offset": off,
                "nbytes": n,
            }
        )
        off += up(n)

    agent = nixl_agent(f"selftest-pub-{os.getpid()}", nixl_agent_config(backends=["UCX"]))
    agent.register_memory(buf)
    idx = {
        "version": a.version,
        "agent_meta": base64.b64encode(agent.get_agent_metadata()).decode(),
        "mem_type": "DRAM",
        "xfer_descs": [[buf.data_ptr(), total, 0]],
        "total_bytes": total,
        "tensors": tensors,
    }
    if a.crc:
        idx["crc32"] = zlib.crc32(memoryview(buf.numpy())) & 0xFFFFFFFF
    os.makedirs(os.path.dirname(os.path.abspath(a.index_path)), exist_ok=True)
    with open(a.index_path + ".tmp", "w") as f:
        json.dump(idx, f)
    os.replace(a.index_path + ".tmp", a.index_path)
    print(f"published v{a.version}: {len(tensors)} tensors, {total / 1e9:.3f} GB -> {a.index_path}", flush=True)
    time.sleep(a.hold)


if __name__ == "__main__":
    main()
