import asyncio
from types import SimpleNamespace

import pytest

from slime.utils import http_utils
from slime.utils.http_utils import sglang_admin_headers


@pytest.mark.unit
def test_no_key_is_a_noop(monkeypatch):
    monkeypatch.delenv("SLIME_SGLANG_ADMIN_API_KEY", raising=False)
    assert sglang_admin_headers() is None
    assert sglang_admin_headers({"X": "1"}, "http://h:1/abort_request") == {"X": "1"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "url", ["http://h:1/abort_request", "http://[::1]:1/flush_cache/", "http://h/pause_generation"]
)
def test_key_added_for_control_endpoints(monkeypatch, url):
    monkeypatch.setenv("SLIME_SGLANG_ADMIN_API_KEY", "secret")
    assert sglang_admin_headers({"X": "1"}, url) == {"Authorization": "Bearer secret", "X": "1"}


@pytest.mark.unit
@pytest.mark.parametrize("url", ["http://h:1/generate", "http://router/workers", "https://rm.example.com/score"])
def test_key_never_sent_to_non_admin_urls(monkeypatch, url):
    monkeypatch.setenv("SLIME_SGLANG_ADMIN_API_KEY", "secret")
    assert sglang_admin_headers(None, url) is None


@pytest.mark.unit
def test_engine_callers_without_url_always_get_the_key(monkeypatch):
    monkeypatch.setenv("SLIME_SGLANG_ADMIN_API_KEY", "secret")
    assert sglang_admin_headers() == {"Authorization": "Bearer secret"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "endpoint", ["begin_weight_update", "end_weight_update", "update_weights_from_tensor", "weights_checker"]
)
def test_weight_update_session_endpoints_get_the_key(monkeypatch, endpoint):
    monkeypatch.setenv("SLIME_SGLANG_ADMIN_API_KEY", "secret")
    assert sglang_admin_headers(None, f"http://h:1/{endpoint}") == {"Authorization": "Bearer secret"}


@pytest.fixture
def reset_admin_key():
    yield
    http_utils.set_sglang_admin_api_key(None)


@pytest.mark.unit
def test_cli_key_wins_over_env(monkeypatch, reset_admin_key):
    monkeypatch.setenv("SLIME_SGLANG_ADMIN_API_KEY", "from-env")
    http_utils.set_sglang_admin_api_key("from-cli")
    assert sglang_admin_headers() == {"Authorization": "Bearer from-cli"}
    http_utils.set_sglang_admin_api_key(None)
    assert sglang_admin_headers() == {"Authorization": "Bearer from-env"}


@pytest.mark.unit
def test_init_http_client_reads_sglang_admin_api_key(monkeypatch, reset_admin_key):
    monkeypatch.delenv("SLIME_SGLANG_ADMIN_API_KEY", raising=False)
    http_utils.init_http_client(SimpleNamespace(sglang_admin_api_key="from-args", rollout_num_engines=0))
    assert sglang_admin_headers(None, "http://h:1/abort_request") == {"Authorization": "Bearer from-args"}
    assert sglang_admin_headers(None, "http://h:1/generate") is None


@pytest.mark.unit
def test_distributed_post_forwards_the_key_to_poster_actors(monkeypatch, reset_admin_key):
    monkeypatch.delenv("SLIME_SGLANG_ADMIN_API_KEY", raising=False)
    http_utils.set_sglang_admin_api_key("secret")
    seen = {}

    class _Remote:
        def remote(self, url, payload, max_retries, headers=None, **kwargs):
            seen["headers"] = headers
            fut = asyncio.get_running_loop().create_future()
            fut.set_result({"ok": True})
            return fut

    monkeypatch.setattr(http_utils, "_distributed_post_enabled", True)
    monkeypatch.setattr(http_utils, "_post_actors", [object()])
    monkeypatch.setattr(http_utils, "_next_actor", lambda: SimpleNamespace(do_post=_Remote()))

    assert asyncio.run(http_utils.post("http://h:1/abort_request", {"abort_all": True})) == {"ok": True}
    assert seen["headers"] == {"Authorization": "Bearer secret"}
