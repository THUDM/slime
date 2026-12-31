import pytest

import slime.utils.http_utils as http_utils

NUM_GPUS = 0


def test_find_available_port_returns_requested_start_when_free(monkeypatch):
    monkeypatch.setattr(http_utils.random, "randint", lambda low, high: 100)
    monkeypatch.setattr(http_utils, "is_port_available", lambda port: True)

    assert http_utils.find_available_port(3000) == 3100


def test_find_available_port_escapes_exhausted_probe_cycle(monkeypatch):
    # base_port + 100 starts at 60000; the legacy +/-42/43 walk cycles through
    # 59957..60041 forever when those ports are busy, even though 60042 is free.
    monkeypatch.setattr(http_utils.random, "randint", lambda low, high: 100)
    calls = []

    def fake_is_port_available(port):
        calls.append(port)
        if len(calls) > 1000:
            raise AssertionError("find_available_port repeated its candidate cycle")
        return port == 60042

    monkeypatch.setattr(http_utils, "is_port_available", fake_is_port_available)

    assert http_utils.find_available_port(59900) == 60042


def test_find_available_port_visits_each_port_once_before_failing(monkeypatch):
    monkeypatch.setattr(http_utils.random, "randint", lambda low, high: 100)
    calls = []

    def fake_is_port_available(port):
        calls.append(port)
        if len(calls) > 70000:
            raise AssertionError("find_available_port did not terminate")
        return False

    monkeypatch.setattr(http_utils, "is_port_available", fake_is_port_available)

    with pytest.raises(RuntimeError, match="No available port"):
        http_utils.find_available_port(59900)

    assert len(calls) == 65535
    assert set(calls) == set(range(1, 65536))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
