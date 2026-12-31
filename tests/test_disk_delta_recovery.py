"""Disk publication/restart contracts without Megatron, CUDA, or a serving process.

The GPU recovery suite additionally exercises SGLang's actual pull/reload path.
Here the filesystem and tensor encoders are real; only collectives and RPCs are
replaced so CI can cover lost replies and restored weights on a CPU runner.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import safetensors.numpy
import safetensors.torch
import torch
import zstandard

NUM_GPUS = 0


@pytest.fixture
def delta_module(monkeypatch):
    module_name = "slime.backends.megatron_utils.update_weight.update_weight_from_distributed"
    base = ModuleType(module_name)

    class Updater:
        def __init__(self, args, *a, **kw):
            self.args = args
            self.weight_version = 0

    base.UpdateWeightFromDistributed = Updater
    monkeypatch.setitem(sys.modules, module_name, base)
    megatron, core = ModuleType("megatron"), ModuleType("megatron.core")
    core.mpu = SimpleNamespace(get_data_parallel_rank=lambda **kw: 0, get_tensor_model_parallel_rank=lambda: 0)
    megatron.core = core
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    name = "slime.backends.megatron_utils.update_weight._delta_recovery_test"
    path = (
        Path(__file__).resolve().parents[1]
        / "slime/backends/megatron_utils/update_weight/update_weight_from_disk_delta.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_gloo_group", lambda: None)
    monkeypatch.setattr(module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(module.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(module.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(module.dist, "all_gather_object", lambda out, value, **kw: out.__setitem__(0, value))
    # A CPU regression must not allocate a CUDA context even on a GPU runner.
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("CPU test")
        return empty(*args, **kwargs)

    monkeypatch.setattr(module.torch, "empty", cpu_empty)
    return module


@pytest.mark.parametrize("encoding", ["xor", "overwrite"])
def test_restart_publishes_restored_weights_above_every_attempt(tmp_path, delta_module, encoding):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"test"}')
    safetensors.torch.save_file({"w": torch.zeros(4)}, base / "model.safetensors")
    source = tmp_path / "versions"
    source.mkdir()
    # Version 7 reached a serving host before the old trainer lost its reply.
    (source / "weight_v000007").mkdir()
    args = SimpleNamespace(
        hf_checkpoint=str(base),
        update_weight_disk_dir=str(source),
        update_weight_delta_encoding=encoding,
        update_weight_delta_checksum="adler32",
        custom_update_weight_post_write_path=None,
    )
    current = {"w": torch.arange(4, dtype=torch.float32) + 5}
    applied = {}
    versions = []

    def make_updater():
        updater = delta_module.UpdateWeightFromDiskDelta(
            args, [], lambda: current, model_name="test", quantization_config=None
        )
        updater.connect_rollout_engines(["engine"], None)
        updater._iter_non_expert_chunks = lambda: iter([list(current.items())])
        updater._iter_expert_chunks = lambda: iter([])
        updater._record_metrics = lambda: None

        def reload():
            directory = Path(updater._version_dir)
            index = json.loads((directory / "model.safetensors.index.json").read_text())
            versions.append(updater.weight_version)
            if "delta_encoding" not in index["metadata"]:
                applied.clear()
                for filename in set(index["weight_map"].values()):
                    for name, value in safetensors.torch.load_file(directory / filename).items():
                        applied[name] = value.view(torch.uint8).numpy().reshape(-1).copy()
            else:
                assert int(index["metadata"]["base_version"]) == versions[-2]
                for filename in set(index["weight_map"].values()):
                    for name, value in safetensors.numpy.load_file(directory / filename).items():
                        delta = np.frombuffer(zstandard.ZstdDecompressor().decompress(value), dtype=np.uint8)
                        if encoding == "xor":
                            applied[name] ^= delta
                        else:
                            count = int(np.frombuffer(delta[:4], dtype="<u4")[0])
                            positions = np.frombuffer(delta[4 : 4 + count * 4], dtype="<u4")
                            applied[name][positions] = delta[4 + count * 4 :]
            np.testing.assert_array_equal(applied["w"], current["w"].view(torch.uint8).numpy())

        updater._reload_engines = reload
        return updater

    updater = make_updater()
    updater.update_weights()
    assert versions == [8]  # Publish actual restored weights, not the original HF baseline.
    current["w"].add_(3)
    updater.update_weights()
    assert versions == [8, 9]
    current["w"].fill_(2)  # Optimizer/model rollback on a replacement trainer.
    replacement = make_updater()
    original_reload = replacement._reload_engines

    def lose_reply():
        original_reload()
        raise TimeoutError("GPU reload reply lost after local pull")

    replacement._reload_engines = lose_reply
    with pytest.raises(TimeoutError):
        replacement.update_weights()
    replacement._reload_engines = original_reload
    replacement.update_weights()
    current["w"].add_(1)
    replacement.update_weights()
    assert versions == [8, 9, 10, 11, 12]
    assert (source / "weight_v000007").exists()
    assert (source / "weight_v000008/config.json").read_text() == (base / "config.json").read_text()


class _FakeGpuTensor:
    def __init__(self, data: torch.Tensor, recorded_streams: list | None = None):
        self._data = data
        self._recorded_streams = recorded_streams
        self.device = SimpleNamespace(type="cuda")

    def detach(self):
        return self

    def contiguous(self):
        return self

    def reshape(self, *shape):
        return _FakeGpuTensor(self._data.reshape(*shape), self._recorded_streams)

    def view(self, dtype):
        return _FakeGpuTensor(self._data.view(dtype), self._recorded_streams)

    def numel(self):
        return self._data.numel()

    def record_stream(self, s):
        if self._recorded_streams is not None:
            self._recorded_streams.append(s)

    def __getitem__(self, item):
        return _FakeGpuTensor(self._data[item], self._recorded_streams)


class _FakePinnedBuf:
    def __init__(self, tensor: torch.Tensor, active_stream: list | None = None, pending_copies: dict | None = None):
        self._tensor = tensor
        self._active_stream = active_stream
        self._pending_copies = pending_copies

    def __getitem__(self, item):
        view = self._tensor[item]
        active_stream = self._active_stream
        pending_copies = self._pending_copies

        class _Slice:
            def copy_(self, src, non_blocking=False):
                raw = src._data if isinstance(src, _FakeGpuTensor) else src
                if non_blocking and active_stream is not None and active_stream[0] is not None:
                    # Poison destination until event.synchronize() runs, proving ordering.
                    view.fill_(0xEE)
                    pending_copies.setdefault(id(active_stream[0]), []).append((view, raw.clone()))
                else:
                    view.copy_(raw)

        return _Slice()

    def numpy(self):
        return self._tensor.numpy()


def _apply_encoded_delta(base: np.ndarray, compressed: np.ndarray, encoding: str) -> np.ndarray:
    out = base.copy()
    raw = np.frombuffer(zstandard.ZstdDecompressor().decompress(bytes(compressed)), dtype=np.uint8)
    if encoding == "xor":
        out ^= raw
    else:
        count = int(np.frombuffer(raw[:4], dtype="<u4")[0])
        positions = np.frombuffer(raw[4 : 4 + count * 4], dtype="<u4")
        out[positions] = raw[4 + count * 4 :]
    return out


def test_choose_pinned_slot_bytes_ignores_outliers(delta_module):
    choose = delta_module._choose_pinned_slot_bytes
    assert choose([]) == 0
    assert choose([0, 0]) == 0
    assert choose([64, 128]) == 1 << 20
    # 99 small MoE experts (6 MiB) + 1 large embedding outlier (620 MiB) -> 8 MiB pow2 slot.
    assert choose([6 << 20] * 99 + [620 << 20]) == 8 << 20
    # 32B dense MLP (250 MiB) + 1.5 GiB embedding -> 256 MiB slot.
    assert choose([250 << 20] * 99 + [1550 << 20]) == 256 << 20
    # 70B dense MLP (448 MiB) + 2.1 GiB embedding -> 512 MiB cap.
    assert choose([448 << 20] * 99 + [2100 << 20]) == 512 << 20
    assert choose([1024 << 20] * 20) == 512 << 20


@pytest.mark.parametrize("encoding", ["xor", "overwrite"])
def test_encode_delta_async_pinned_inplace_and_outlier_chunking(delta_module, monkeypatch, encoding):
    from contextlib import contextmanager

    slot_limit = 8
    monkeypatch.setattr(delta_module, "_MIN_PINNED_SLOT_BYTES", slot_limit)
    monkeypatch.setattr(delta_module, "_MAX_PINNED_SLOT_BYTES", slot_limit)
    monkeypatch.setattr(delta_module, "_PINNED_POOL_BUDGET_BYTES", slot_limit * 4)
    monkeypatch.setattr(delta_module, "NUM_WORKERS", 4)

    pinned_allocs: list[int] = []
    recorded_streams: list[object] = []
    worker_devices: list[int] = []
    wait_calls = 0
    stream_syncs = 0
    pending_copies: dict[int, list] = {}
    active_stream = [None]
    real_empty = torch.empty

    class _FakeStream:
        def wait_stream(self, _other):
            nonlocal wait_calls
            wait_calls += 1

        def synchronize(self):
            nonlocal stream_syncs
            stream_syncs += 1

    class _FakeEvent:
        def __init__(self):
            self._copies = []

        def record(self, stream):
            self._copies = pending_copies.pop(id(stream), [])

        def synchronize(self):
            for dst, src in self._copies:
                dst.copy_(src)
            self._copies = []

    @contextmanager
    def fake_stream_ctx(s):
        prev = active_stream[0]
        active_stream[0] = s
        try:
            yield
        finally:
            active_stream[0] = prev

    def fake_empty_wrapped(*size, **kwargs):
        if kwargs.pop("pin_memory", False):
            pinned_allocs.append(size[0])
            return _FakePinnedBuf(real_empty(*size, **kwargs), active_stream, pending_copies)
        return real_empty(*size, **kwargs)

    d2h = _FakeStream()
    monkeypatch.setattr(delta_module.torch, "empty", fake_empty_wrapped)
    monkeypatch.setattr(
        delta_module.accelerator,
        "initialize_accelerator",
        lambda: SimpleNamespace(supports=lambda cap: cap in {"streams", "events"}),
    )
    monkeypatch.setattr(delta_module.accelerator, "current_device", lambda: 3)
    monkeypatch.setattr(delta_module.accelerator, "set_device", lambda dev: worker_devices.append(dev))
    monkeypatch.setattr(delta_module.accelerator, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(delta_module.accelerator, "new_stream", lambda: d2h)
    monkeypatch.setattr(delta_module.accelerator, "new_event", lambda: _FakeEvent())
    monkeypatch.setattr(delta_module.accelerator, "stream", fake_stream_ctx)

    updater = object.__new__(delta_module.UpdateWeightFromDiskDelta)
    updater.delta_encoding = encoding
    updater.checksum_algorithm = "adler32"

    # 20 small tensors (8B) + 1 oversized outlier (25B > 8B) + 1 empty tensor.
    base_arrays = {f"small_{i}": np.arange(8, dtype=np.uint8) + i for i in range(20)}
    base_arrays["outlier"] = np.arange(25, dtype=np.uint8)
    base_arrays["empty"] = np.empty(0, dtype=np.uint8)
    initial_copy = {name: arr.copy() for name, arr in base_arrays.items()}
    updater._snapshot = base_arrays

    small_0_buf_id = id(updater._snapshot["small_0"])
    unchanged_buf_id = id(updater._snapshot["small_1"])

    updated = {name: arr.copy() for name, arr in base_arrays.items()}
    updated["small_0"][0] ^= 0x55
    updated["small_5"][4] ^= 0x2A
    updated["outlier"][0] ^= 0x33
    updated["outlier"][-1] ^= 0x77

    gpu_tensors = [
        (name, _FakeGpuTensor(torch.from_numpy(arr.copy()), recorded_streams)) for name, arr in updated.items()
    ]
    updater._iter_hf_tensors = lambda: iter(gpu_tensors)
    updater._encode_delta()

    assert len(pinned_allocs) == 4 and all(sz == slot_limit for sz in pinned_allocs)
    assert wait_calls > 0 and stream_syncs == 1
    assert len(recorded_streams) == 20 and all(s is d2h for s in recorded_streams)
    assert worker_devices and all(dev == 3 for dev in worker_devices)
    # In-place update preserved buffer identity; unchanged tensor produced no delta.
    assert id(updater._snapshot["small_0"]) == small_0_buf_id
    assert id(updater._snapshot["small_1"]) == unchanged_buf_id
    assert set(updater._delta.keys()) == {"small_0", "small_5", "outlier"}
    for name, expected in updated.items():
        np.testing.assert_array_equal(updater._snapshot[name], expected)
        if name in updater._delta:
            decoded = _apply_encoded_delta(initial_copy[name], updater._delta[name], encoding)
            np.testing.assert_array_equal(decoded, expected)
            assert updater._checksums[name] == delta_module.checksum("adler32", expected)


@pytest.mark.parametrize("failure_mode", ["missing_key", "initializer_error"])
def test_encode_delta_worker_failure_does_not_deadlock(delta_module, monkeypatch, failure_mode):
    from contextlib import nullcontext

    slot_limit = 8
    monkeypatch.setattr(delta_module, "_MIN_PINNED_SLOT_BYTES", slot_limit)
    monkeypatch.setattr(delta_module, "_MAX_PINNED_SLOT_BYTES", slot_limit)
    monkeypatch.setattr(delta_module, "_PINNED_POOL_BUDGET_BYTES", slot_limit * 4)
    monkeypatch.setattr(delta_module, "NUM_WORKERS", 8)

    real_empty = torch.empty

    def fake_empty_wrapped(*size, **kwargs):
        if kwargs.pop("pin_memory", False):
            return _FakePinnedBuf(real_empty(*size, **kwargs))
        return real_empty(*size, **kwargs)

    monkeypatch.setattr(delta_module.torch, "empty", fake_empty_wrapped)
    if failure_mode == "initializer_error":
        monkeypatch.setattr(
            delta_module.accelerator,
            "initialize_accelerator",
            lambda: SimpleNamespace(supports=lambda cap: cap in {"streams", "events"}),
        )
        monkeypatch.setattr(delta_module.accelerator, "current_device", lambda: 1)
        monkeypatch.setattr(
            delta_module.accelerator,
            "set_device",
            lambda _dev: (_ for _ in ()).throw(RuntimeError("bad device")),
        )
        monkeypatch.setattr(delta_module.accelerator, "current_stream", lambda: SimpleNamespace())
        monkeypatch.setattr(
            delta_module.accelerator,
            "new_stream",
            lambda: SimpleNamespace(wait_stream=lambda _s: None, synchronize=lambda: None),
        )
        monkeypatch.setattr(
            delta_module.accelerator,
            "new_event",
            lambda: SimpleNamespace(record=lambda _s: None, synchronize=lambda: None),
        )
        monkeypatch.setattr(delta_module.accelerator, "stream", lambda _s: nullcontext())
    else:
        monkeypatch.setattr(delta_module.accelerator, "initialize_accelerator", lambda: None)

    updater = object.__new__(delta_module.UpdateWeightFromDiskDelta)
    updater.delta_encoding = "xor"
    updater.checksum_algorithm = "adler32"
    updater._snapshot = {f"w{i}": np.zeros(8, dtype=np.uint8) for i in range(12)}
    names = [f"missing_{i}" for i in range(12)] if failure_mode == "missing_key" else [f"w{i}" for i in range(12)]
    tensors = [(n, _FakeGpuTensor(torch.ones(8, dtype=torch.uint8))) for n in names]
    updater._iter_hf_tensors = lambda: iter(tensors)

    expected_exc = KeyError if failure_mode == "missing_key" else RuntimeError
    with pytest.raises(expected_exc):
        updater._encode_delta()


def test_delta_failure_resets_needs_full_sync(tmp_path, delta_module, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"test"}')
    safetensors.torch.save_file({"w": torch.zeros(4)}, base / "model.safetensors")
    source = tmp_path / "versions"
    source.mkdir()
    args = SimpleNamespace(
        hf_checkpoint=str(base),
        update_weight_disk_dir=str(source),
        update_weight_delta_encoding="xor",
        update_weight_delta_checksum="adler32",
        custom_update_weight_post_write_path=None,
    )
    current = {"w": torch.arange(4, dtype=torch.float32)}
    updater = delta_module.UpdateWeightFromDiskDelta(
        args, [], lambda: current, model_name="test", quantization_config=None
    )
    updater.connect_rollout_engines(["engine"], None)
    updater._iter_non_expert_chunks = lambda: iter([list(current.items())])
    updater._iter_expert_chunks = lambda: iter([])
    updater._record_metrics = lambda: None
    updater._reload_engines = lambda: None

    updater.update_weights()
    assert updater._needs_full_sync is False

    real_makedirs = delta_module.os.makedirs
    monkeypatch.setattr(delta_module.os, "makedirs", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        updater.update_weights()
    assert updater._needs_full_sync is True
    monkeypatch.setattr(delta_module.os, "makedirs", real_makedirs)

    current["w"].add_(1)
    updater.update_weights()
    index = json.loads((Path(updater._version_dir) / "model.safetensors.index.json").read_text())
    assert "delta_encoding" not in index["metadata"]
    assert updater._needs_full_sync is False

    updater._reload_engines = lambda: (_ for _ in ()).throw(RuntimeError("engine pull failed"))
    current["w"].add_(2)
    with pytest.raises(RuntimeError, match="engine pull failed"):
        updater.update_weights()
    assert updater._needs_full_sync is True


def test_acquire_slot_handles_timeout_after_workers_complete(delta_module, monkeypatch):
    import queue as stdlib_queue
    import time

    slot_limit = 8
    monkeypatch.setattr(delta_module, "_MIN_PINNED_SLOT_BYTES", slot_limit)
    monkeypatch.setattr(delta_module, "_MAX_PINNED_SLOT_BYTES", slot_limit)
    monkeypatch.setattr(delta_module, "_PINNED_POOL_BUDGET_BYTES", slot_limit * 4)
    monkeypatch.setattr(delta_module, "NUM_WORKERS", 4)

    real_empty = torch.empty
    real_queue_cls = stdlib_queue.Queue
    injected = False

    class _TimeoutOnceQueue(real_queue_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._gets = 0

        def get(self, block=True, timeout=None):
            nonlocal injected
            self._gets += 1
            if not injected and self._gets == 5:
                injected = True
                deadline = time.monotonic() + 5.0
                while self.qsize() < 4 and time.monotonic() < deadline:
                    time.sleep(0.001)
                assert self.qsize() == 4
                time.sleep(0.01)
                raise stdlib_queue.Empty
            return super().get(block=block, timeout=timeout)

    monkeypatch.setattr(delta_module.queue, "Queue", _TimeoutOnceQueue)
    monkeypatch.setattr(
        delta_module.torch,
        "empty",
        lambda *size, **kw: (
            _FakePinnedBuf(real_empty(*size, **{k: v for k, v in kw.items() if k != "pin_memory"}))
            if kw.get("pin_memory")
            else real_empty(*size, **kw)
        ),
    )
    monkeypatch.setattr(delta_module.accelerator, "initialize_accelerator", lambda: None)

    updater = object.__new__(delta_module.UpdateWeightFromDiskDelta)
    updater.delta_encoding = "xor"
    updater.checksum_algorithm = "adler32"
    updater._snapshot = {f"w{i}": np.zeros(8, dtype=np.uint8) for i in range(8)}
    tensors = [(f"w{i}", _FakeGpuTensor(torch.zeros(8, dtype=torch.uint8))) for i in range(8)]
    updater._iter_hf_tensors = lambda: iter(tensors)
    updater._encode_delta()
    assert injected
    assert updater._delta == {}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
