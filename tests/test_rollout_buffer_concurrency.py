import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from slime_plugins.rollout_buffer import buffer as server

NUM_GPUS = 0
pytestmark = pytest.mark.unit


def _install_buffer(monkeypatch, group_size=1, **kwargs):
    buffer = server.RolloutBuffer(group_size=group_size, **kwargs)
    monkeypatch.setattr(server, "buffer", buffer)
    return buffer


def _get_rollout_data():
    return asyncio.run(server.get_rollout_data(None))


def test_write_after_read_counts_toward_next_batch(monkeypatch):
    buffer = _install_buffer(monkeypatch)
    a = {"instance_id": "A", "uid": "A1", "reward": 2}
    b = {"instance_id": "B", "uid": "B1", "reward": 8}
    buffer.write(a)
    read = buffer.read

    def read_then_write(**kwargs):
        result = read(**kwargs)
        # Finish the write after read releases the lock but before the route resumes.
        writer.submit(buffer.write, b).result(timeout=5)
        return result

    with ThreadPoolExecutor(max_workers=1) as writer, monkeypatch.context() as patch:
        patch.setattr(buffer, "read", read_then_write)
        first = _get_rollout_data()
    second = _get_rollout_data()

    for response, item in [(first, a), (second, b)]:
        assert response.success
        assert response.data["data"] == [item]
        meta = response.data["meta_info"]
        assert meta["total_samples"] == meta["num_groups"] == meta["avg_group_size"] == 1
        assert meta["avg_reward"] == item["reward"]


def test_concurrent_writes_preserve_total_samples(monkeypatch):
    group_size = 8
    num_groups = 64
    buffer = _install_buffer(monkeypatch, group_size=group_size)
    group_ready = threading.Barrier(2, timeout=5)

    def write_groups():
        for i in range(num_groups):
            for j in range(group_size):
                buffer.write({"instance_id": i, "reward": j})
            # Race the next group's writes against the reader on each round.
            group_ready.wait()

    batches = []
    with ThreadPoolExecutor(max_workers=1) as writer:
        pending = writer.submit(write_groups)
        for _ in range(num_groups):
            group_ready.wait()
            response = _get_rollout_data()
            if response.success:
                batches.append(response.data)
        pending.result(timeout=5)

    assert len(batches) > 1
    assert buffer.total_read == buffer.total_written == num_groups * group_size
    assert sum(batch["meta_info"]["total_samples"] for batch in batches) == buffer.total_written


def test_regular_read_preserves_temp_data():
    buffer = server.RolloutBuffer(group_size=1)
    item = {"instance_id": "A", "reward": 2}
    buffer.write(item)
    assert buffer.read()["data"] == [item]
    assert buffer.buffer.temp_data == {"A": [item]}


def test_partial_group_preserves_stats_until_complete(monkeypatch):
    buffer = _install_buffer(monkeypatch, group_size=2)
    first = {"instance_id": "A", "reward": 2}
    buffer.write(first)
    response = _get_rollout_data()
    assert not response.success
    assert response.data == {"data": [], "meta_info": {}}
    assert buffer.buffer.temp_data == {"A": [first]}

    buffer.write({"instance_id": "A", "reward": 8})
    response = _get_rollout_data()
    assert response.success
    assert response.data["meta_info"]["total_samples"] == 2
    assert response.data["meta_info"]["avg_reward"] == 5
    assert buffer.buffer.temp_data == {}


def test_filtered_batch_preserves_temp_data(monkeypatch):
    buffer = _install_buffer(monkeypatch, transform_group_func=lambda group, task: (group[0], []))
    item = {"instance_id": "A", "reward": 2}
    buffer.write(item)
    response = _get_rollout_data()
    assert not response.success
    assert response.data["data"] == []
    assert response.data["meta_info"]["total_samples"] == 1
    assert buffer.buffer.temp_data == {"A": [item]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
