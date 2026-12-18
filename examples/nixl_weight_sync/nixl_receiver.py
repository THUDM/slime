"""Reference NIXL weight receiver for `--update-weight-transport=nixl` (one per SGLang engine).

Runs next to an SGLang server on the rollout host and listens on the engine port plus
`--update-weight-nixl-port-offset` (default 100).

POST /nixl_update {"version": N, "meta_path": "<path of the trainer's v<N>.json index>"}
  1. NIXL READ (UCX/RDMA) of the trainer's registered GPU bucket(s) into host DRAM.
  2. Hand the weights to the engine as a safetensors checkpoint on tmpfs (--shm-root).
  3. Call the engine's /update_weights_from_disk with weight_version=str(N).
  -> {"ok": true, "weight_version": "N", "secs", "read_s", "write_s", "load_s", "nbytes", "GBps", "mode"}
GET /health -> {"ok": true, "last_version": ...}

Zero-copy (the default): the safetensors file is preallocated on tmpfs, mmap'ed and registered
with NIXL once per tensor layout, so every later version is READ directly into the file
(write_s ~ 0). Two slots alternate so the file the engine loaded last is never overwritten.
--no-zero-copy (or an index with crc32) READs into a scratch buffer and writes a new file.

Index JSON written by slime's UpdateWeightFromNixl:
  {"version": N, "agent_name": str, "agent_meta": b64(bytes), "mem_type": "VRAM"|"DRAM",
   "xfer_descs": [[addr, len, devId], ...],     # remote regions, concatenated in order
   "total_bytes": int,
   "tensors": [{"name", "dtype", "shape", "offset", "nbytes"}, ...],  # offset into the concatenation
   "crc32": optional int over the concatenation}

When an admin key is configured, /nixl_update also requires `Authorization: Bearer <key>`
(slime's SGLangEngine.nixl_update sends it).

The engine must be able to read --shm-root (same host; share /dev/shm or use --ipc host in
containers). If the engine runs with --admin-api-key, pass the same key via --admin-key-file or
SLIME_SGLANG_ADMIN_API_KEY.
"""

import argparse
import base64
import bisect
import hmac
import json
import mmap
import os
import shutil
import socket
import struct
import threading
import time
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from nixl._api import nixl_agent, nixl_agent_config

ST_DTYPE = {
    "bfloat16": "BF16",
    "float16": "F16",
    "float32": "F32",
    "float64": "F64",
    "int64": "I64",
    "int32": "I32",
    "int16": "I16",
    "int8": "I8",
    "uint8": "U8",
    "bool": "BOOL",
    "float8_e4m3fn": "F8_E4M3",
    "float8_e5m2": "F8_E5M2",
}
NON_WEIGHT_SUFFIXES = (".json", ".txt", ".model", ".py", ".tiktoken")


def st_dtype(d: str) -> str:
    d = d.replace("torch.", "")
    if d in ST_DTYPE:
        return ST_DTYPE[d]
    if d.upper() in ST_DTYPE.values():
        return d.upper()
    raise ValueError(f"unsupported dtype {d}")


class Receiver:
    def __init__(self, args):
        self.args = args
        self.agent = nixl_agent(
            f"slime-nixl-recv-{socket.gethostname()}-{args.engine_port}", nixl_agent_config(backends=["UCX"])
        )
        self.remote = {}  # agent name -> metadata bytes
        self.buf = None
        self.lock = threading.Lock()
        self.last_version = None
        self.admin_key = (
            open(args.admin_key_file).read().strip()
            if args.admin_key_file
            else os.environ.get("SLIME_SGLANG_ADMIN_API_KEY")
        )
        self.root = os.path.join(args.shm_root, str(args.engine_port))
        os.makedirs(self.root, exist_ok=True)
        self.slots = {}  # zero-copy: slot id -> registered mmap of a preallocated safetensors file
        self.next_slot = 0

    # ---- NIXL ----
    def _peer(self, meta_b64: str, agent_name: str | None = None) -> str:
        """One live trainer at a time: reuse it if the metadata is unchanged; otherwise
        drop every cached remote agent (trainer restarted, same or new name) and load the new one."""
        meta = base64.b64decode(meta_b64)
        for name, m in self.remote.items():
            if m == meta:
                return name
        for name in list(self.remote):  # must remove BEFORE add: same-name reload -> NIXL_ERR_NOT_ALLOWED
            try:
                self.agent.remove_remote_agent(name)
            except Exception as e:
                print(f"remove_remote_agent({name}) ignored: {e!r}", flush=True)
            del self.remote[name]
        name = self.agent.add_remote_agent(meta)
        name = name.decode() if isinstance(name, bytes) else name
        if agent_name and name != agent_name:
            print(f"warning: index agent_name={agent_name} but metadata says {name}", flush=True)
        self.remote[name] = meta
        print(f"loaded remote agent {name}", flush=True)
        return name

    def _local_buf(self, nbytes: int) -> torch.Tensor:
        if self.buf is None or self.buf.numel() < nbytes:
            if self.buf is not None:
                self.agent.deregister_memory(self.buf_reg)
            self.buf = torch.empty(nbytes, dtype=torch.uint8)
            self.buf_reg = self.agent.register_memory(self.buf)
        return self.buf[:nbytes]

    def _xfer(self, ldescs, rdescs, mem_type, peer):
        local = self.agent.get_xfer_descs(ldescs, "DRAM")
        remote = self.agent.get_xfer_descs(rdescs, mem_type)
        h = self.agent.initialize_xfer("READ", local, remote, peer, b"")
        try:
            st = self.agent.transfer(h)
            deadline = time.time() + self.args.xfer_timeout
            while st != "DONE":
                if st == "ERR":
                    raise RuntimeError("NIXL transfer error")
                if time.time() > deadline:
                    raise TimeoutError("NIXL transfer timeout")
                st = self.agent.check_xfer_state(h)
        finally:
            self.agent.release_xfer_handle(h)

    # ---- zero-copy: RDMA straight into a preallocated safetensors file on tmpfs ----
    def _drop_slot(self, sid):
        s = self.slots.pop(sid, None)
        if not s:
            return
        self.agent.deregister_memory(s["reg"])
        del s["data"], s["t"]
        s["mm"].close()
        shutil.rmtree(s["dir"], ignore_errors=True)

    def _slot(self, idx: dict, sid: int) -> dict:
        """File layout depends only on (name, dtype, shape, nbytes) in remote-offset order, so a slot is
        built + NIXL-registered once and every later version is READ directly into it."""
        order = sorted((t for t in idx["tensors"]), key=lambda t: int(t["offset"]))
        key = json.dumps([[t["name"], t["dtype"], list(t["shape"]), int(t["nbytes"])] for t in order])
        s = self.slots.get(sid)
        if s and s["key"] == key:
            return s
        self._drop_slot(sid)
        d = os.path.join(self.root, f"slot{sid}")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for f in os.listdir(self.args.base_model):
            if f.endswith(NON_WEIGHT_SUFFIXES) and not f.endswith(".safetensors.index.json"):
                shutil.copy2(os.path.join(self.args.base_model, f), d)
        header, pos, fpos = {}, 0, {}
        for t in order:
            n = int(t["nbytes"])
            header[t["name"]] = {
                "dtype": st_dtype(t["dtype"]),
                "shape": list(t["shape"]),
                "data_offsets": [pos, pos + n],
            }
            fpos[t["name"]] = (pos, n)
            pos += n
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * (-len(hb) % 8)
        ds = 8 + len(hb)
        fd = os.open(os.path.join(d, "model.safetensors"), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd, ds + pos)
            mm = mmap.mmap(fd, ds + pos)
        finally:
            os.close(fd)
        mm[:8] = struct.pack("<Q", len(hb))
        mm[8:ds] = hb
        t = torch.frombuffer(mm, dtype=torch.uint8)
        data = t[ds:]
        reg = self.agent.register_memory(data)
        s = {"key": key, "dir": d, "mm": mm, "t": t, "data": data, "reg": reg, "fpos": fpos, "nbytes": pos}
        self.slots[sid] = s
        print(f"zero-copy slot{sid}: {len(fpos)} tensors, {pos/1e9:.3f} GB registered at {d}", flush=True)
        return s

    def read_into_slot(self, idx: dict, s: dict):
        peer = self._peer(idx["agent_meta"], idx.get("agent_name"))
        regions = [tuple(int(x) for x in r) for r in (idx.get("xfer_descs") or idx["desc_list"])]
        starts, acc = [], 0
        for r in regions:
            starts.append(acc)
            acc += r[1]
        base = s["data"].data_ptr()
        ldescs, rdescs = [], []
        # plan is rebuilt from THIS index's remote offsets every time (only the file layout is cached)
        for t in sorted(idx["tensors"], key=lambda t: int(t["offset"])):
            off, n = int(t["offset"]), int(t["nbytes"])
            fpos, fn = s["fpos"][t["name"]]
            assert fn == n, t["name"]
            if n == 0:
                continue
            i = bisect.bisect_right(starts, off) - 1
            addr, ln, dev = regions[i]
            if off + n > starts[i] + ln:
                raise RuntimeError(f"tensor at offset {off} straddles remote regions")
            ra, la = addr + off - starts[i], base + fpos
            if (
                rdescs
                and rdescs[-1][2] == dev
                and rdescs[-1][0] + rdescs[-1][1] == ra
                and ldescs[-1][0] + ldescs[-1][1] == la
            ):
                rdescs[-1] = (rdescs[-1][0], rdescs[-1][1] + n, dev)  # coalesce contiguous runs
                ldescs[-1] = (ldescs[-1][0], ldescs[-1][1] + n, 0)
            else:
                rdescs.append((ra, n, dev))
                ldescs.append((la, n, 0))
        self._xfer(ldescs, rdescs, idx.get("mem_type", "DRAM"), peer)
        return len(rdescs)

    def read(self, idx: dict) -> torch.Tensor:
        peer = self._peer(idx["agent_meta"], idx.get("agent_name"))
        rdescs = [tuple(int(x) for x in d) for d in (idx.get("xfer_descs") or idx["desc_list"])]
        total = sum(d[1] for d in rdescs)
        assert total == int(idx.get("total_bytes", total)), "total_bytes mismatch"
        buf = self._local_buf(total)
        base, off, ldescs = buf.data_ptr(), 0, []
        for _, ln, _ in rdescs:
            ldescs.append((base + off, ln, 0))
            off += ln
        self._xfer(ldescs, rdescs, idx.get("mem_type", "DRAM"), peer)
        if "crc32" in idx:
            got = zlib.crc32(memoryview(buf.numpy())) & 0xFFFFFFFF
            if got != int(idx["crc32"]):
                raise RuntimeError(f"crc mismatch: got {got} want {idx['crc32']}")
        return buf

    # ---- safetensors into tmpfs ----
    def write(self, idx: dict, buf: torch.Tensor, version: int) -> str:
        d = os.path.join(self.root, f"v{version:06d}")
        tmp = d + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for f in os.listdir(self.args.base_model):  # config/tokenizer files, no weights
            if f.endswith(NON_WEIGHT_SUFFIXES) and not f.endswith(".safetensors.index.json"):
                shutil.copy2(os.path.join(self.args.base_model, f), tmp)
        mv = memoryview(buf.numpy())
        header, pos, order = {}, 0, []
        for t in idx["tensors"]:
            n = int(t["nbytes"])
            header[t["name"]] = {
                "dtype": st_dtype(t["dtype"]),
                "shape": list(t["shape"]),
                "data_offsets": [pos, pos + n],
            }
            order.append((int(t["offset"]), n))
            pos += n
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * (-len(hb) % 8)
        with open(os.path.join(tmp, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for o, n in order:
                f.write(mv[o : o + n])
        shutil.rmtree(d, ignore_errors=True)
        os.rename(tmp, d)
        return d

    # ---- engine ----
    def load(self, path: str, version: int) -> dict:
        body = json.dumps({"model_path": path, "flush_cache": True, "weight_version": str(version)}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.args.engine_port}/update_weights_from_disk",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.admin_key}"} if self.admin_key else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=self.args.load_timeout) as r:
            out = json.loads(r.read() or b"{}")
        if not out.get("success", True):
            raise RuntimeError(f"engine update failed: {out}")
        return out

    def update(self, version: int, meta_path: str) -> dict:
        with self.lock:
            t0 = time.time()
            idx = json.load(open(meta_path))
            if int(idx.get("version", version)) != version:
                raise ValueError(f"index version {idx.get('version')} != requested {version}")
            zero_copy = self.args.zero_copy and "crc32" not in idx  # crc is over the remote layout -> copy path
            extra = {"mode": "zero-copy" if zero_copy else "copy"}
            if zero_copy:
                sid = self.next_slot
                s = self._slot(idx, sid)  # no-op after the first version (same layout)
                t1 = time.time()
                extra["ndescs"] = self.read_into_slot(idx, s)
                t2 = time.time()
                path, nb = s["dir"], s["nbytes"]
                read_s, write_s = t2 - t1, t1 - t0  # write_s = slot setup/index parse only
            else:
                buf = self.read(idx)
                t1 = time.time()
                path = self.write(idx, buf, version)
                t2 = time.time()
                nb = buf.numel()
                read_s, write_s = t1 - t0, t2 - t1
            self.load(path, version)
            t3 = time.time()
            if zero_copy:
                self.next_slot ^= 1  # never overwrite the file the engine loaded last
            for f in os.listdir(self.root):  # drop stale copy-mode version dirs; keep slots + live path
                fp = os.path.join(self.root, f)
                if f.startswith("v") and fp != path:
                    shutil.rmtree(fp, ignore_errors=True)
            self.last_version = version
            return {
                "ok": True,
                "weight_version": str(version),
                "secs": t3 - t0,
                "read_s": read_s,
                "write_s": write_s,
                "load_s": t3 - t2,
                "nbytes": nb,
                "GBps": nb / max(read_s, 1e-9) / 1e9,
                **extra,
            }


def make_handler(rx: Receiver):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._send(
                    200, {"ok": True, "last_version": rx.last_version, "engine_port": rx.args.engine_port}
                )
            self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            if self.path != "/nixl_update":
                return self._send(404, {"ok": False, "error": "not found"})
            if rx.admin_key and not hmac.compare_digest(
                self.headers.get("Authorization", ""), f"Bearer {rx.admin_key}"
            ):
                return self._send(401, {"ok": False, "error": "unauthorized"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                out = rx.update(int(req["version"]), req["meta_path"])
                print("UPDATE", json.dumps(out), flush=True)
                self._send(200, out)
            except Exception as e:  # report, keep serving
                print("UPDATE-FAIL", repr(e), flush=True)
                self._send(500, {"ok": False, "error": repr(e)})

    return H


def main():
    p = argparse.ArgumentParser(description="NIXL weight receiver for one SGLang engine")
    p.add_argument("--engine-port", type=int, required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=None, help="listen port (default: engine port + 100)")
    p.add_argument(
        "--base-model", required=True, help="HF dir the engine was started from (config/tokenizer files are copied)"
    )
    p.add_argument(
        "--admin-key-file", default=None, help="file with the engine admin API key (else $SLIME_SGLANG_ADMIN_API_KEY)"
    )
    p.add_argument("--shm-root", default="/dev/shm/slime-nixl")
    p.add_argument("--xfer-timeout", type=float, default=120)
    p.add_argument("--load-timeout", type=float, default=600)
    p.add_argument(
        "--no-zero-copy",
        dest="zero_copy",
        action="store_false",
        help="READ into a scratch buffer and write a new safetensors file per version",
    )
    a = p.parse_args()
    rx = Receiver(a)
    port = a.port or a.engine_port + 100
    print(f"nixl_receiver listening on: :{port} -> engine :{a.engine_port}", flush=True)
    ThreadingHTTPServer((a.host, port), make_handler(rx)).serve_forever()


if __name__ == "__main__":
    main()
