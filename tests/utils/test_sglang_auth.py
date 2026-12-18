"""SGLang API keys: header selection, resolution, generation, attach carry-over, redaction.

The cross-check class runs only where SGLang is installed (the CI image). It asserts that
what slime sends is accepted by SGLang's own ``decide_request_auth`` for every route slime
calls, so an SGLang release that re-levels a route breaks CI instead of a training run.
"""

import json
from argparse import Namespace
from pathlib import Path

import pytest

from slime.utils.sglang_auth import (
    GENERATED_FLAG,
    REDACTED,
    ROUTE_AUTH_LEVELS,
    SGLangKeys,
    adopt_sglang_api_keys,
    credentials_from_args,
    ensure_sglang_api_keys,
    is_secret_name,
    redact_command,
    redact_secrets_in_mapping,
    redacted_vars,
    resolve_sglang_api_keys,
    route_auth_level,
    router_auth_headers,
    sglang_auth_headers,
    with_serving_credentials,
)

NUM_GPUS = 0

K, A = "key-normal", "key-admin"


def _args(**overrides):
    base = dict(
        sglang_api_key=None,
        sglang_admin_api_key=None,
        sglang_disable_api_key_generation=False,
        rollout_external=False,
        sglang_router_ip=None,
    )
    base.update(overrides)
    return Namespace(**base)


# ---------------------------------------------------------------- headers


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/generate", f"Bearer {K}"),
        ("generate", f"Bearer {K}"),
        ("/get_weight_version", f"Bearer {K}"),
        ("/v1/loads?include=core,disagg,queues", f"Bearer {K}"),
        ("/server_info", f"Bearer {K}"),
        ("/not_a_listed_route", f"Bearer {K}"),  # unknown routes are "normal", as in SGLang
        ("/release_memory_occupation", f"Bearer {A}"),
        ("update_weights_from_tensor", f"Bearer {A}"),
        ("/pause_generation", f"Bearer {A}"),
        ("/flush_cache", f"Bearer {A}"),  # admin_optional switches to A when A is set
        ("/abort_request", f"Bearer {A}"),
        ("/post_process_weights", f"Bearer {A}"),
        ("/pull_weights", f"Bearer {A}"),
        ("/health_generate", None),
        ("/health", None),
        ("/metrics", None),
    ],
)
def test_headers_with_both_keys(path, expected):
    headers = sglang_auth_headers(SGLangKeys(K, A), path)
    assert headers.get("Authorization") == expected


def test_headers_accept_args_objects_and_missing_keys():
    assert sglang_auth_headers(_args(sglang_api_key=K, sglang_admin_api_key=A), "/flush_cache") == {
        "Authorization": f"Bearer {A}"
    }
    assert sglang_auth_headers(None, "/generate") == {}
    assert sglang_auth_headers(Namespace(), "/flush_cache") == {}
    # never the literal "Bearer None"
    assert sglang_auth_headers(SGLangKeys(), "/release_memory_occupation") == {}


def test_admin_optional_falls_back_to_the_normal_key_when_no_admin_key_is_set():
    assert sglang_auth_headers(SGLangKeys(api_key=K), "/flush_cache") == {"Authorization": f"Bearer {K}"}
    assert sglang_auth_headers(SGLangKeys(admin_api_key=A), "/generate") == {}


def test_route_table_levels_are_known():
    assert set(ROUTE_AUTH_LEVELS.values()) <= {"normal", "admin_optional", "admin_force"}
    assert route_auth_level("/health_generate") == "open"
    assert route_auth_level("/flush_cache") == "admin_optional"


def test_router_data_plane_header_is_the_normal_key_only():
    assert router_auth_headers(SGLangKeys(K, A)) == {"Authorization": f"Bearer {K}"}
    assert router_auth_headers(_args(sglang_api_key=K, sglang_admin_api_key=A)) == {"Authorization": f"Bearer {K}"}
    # The admin key never goes through the router, and "no key" means no header at all.
    assert router_auth_headers(SGLangKeys(admin_api_key=A)) == {}
    assert router_auth_headers(SGLangKeys()) == {}
    assert router_auth_headers(None) == {}


# ---------------------------------------------------------------- resolution


def test_resolve_reads_the_admin_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", A)
    args = _args()
    resolve_sglang_api_keys(args)
    assert args.sglang_admin_api_key == A and args.sglang_api_key is None


def test_resolve_prefers_the_flag_over_the_environment(monkeypatch):
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "from-env")
    args = _args(sglang_admin_api_key=A)
    resolve_sglang_api_keys(args)
    assert args.sglang_admin_api_key == A


def test_resolve_never_generates(monkeypatch):
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    args = _args()
    resolve_sglang_api_keys(args)
    assert args.sglang_api_key is None and args.sglang_admin_api_key is None
    assert not hasattr(args, GENERATED_FLAG)


def test_resolve_rejects_equal_keys_without_printing_them():
    with pytest.raises(ValueError, match="must differ") as exc:
        resolve_sglang_api_keys(_args(sglang_api_key="same-secret", sglang_admin_api_key="same-secret"))
    assert "same-secret" not in str(exc.value)


def test_resolve_ignores_a_namespace_without_the_fields():
    args = Namespace()
    resolve_sglang_api_keys(args)  # older SGLang: nothing to do, must not raise
    assert vars(args) == {}


# ---------------------------------------------------------------- generation


def test_ensure_generates_both_keys_distinct():
    args = _args()
    assert ensure_sglang_api_keys(args) is True
    assert args.sglang_api_key and args.sglang_admin_api_key
    assert args.sglang_api_key != args.sglang_admin_api_key
    assert len(args.sglang_api_key) >= 32
    assert getattr(args, GENERATED_FLAG) is True


def test_ensure_only_fills_what_is_missing():
    args = _args(sglang_api_key=K)
    assert ensure_sglang_api_keys(args) is True
    assert args.sglang_api_key == K and args.sglang_admin_api_key and args.sglang_admin_api_key != K


def test_ensure_with_explicit_keys_generates_nothing():
    args = _args(sglang_api_key=K, sglang_admin_api_key=A)
    assert ensure_sglang_api_keys(args) is False
    assert (args.sglang_api_key, args.sglang_admin_api_key) == (K, A)
    assert getattr(args, GENERATED_FLAG) is False


@pytest.mark.parametrize(
    "overrides",
    [
        dict(sglang_disable_api_key_generation=True),
        dict(rollout_external=True),  # servers already exist with keys slime did not choose
    ],
)
def test_ensure_skips_when_slime_does_not_own_the_servers(overrides):
    args = _args(**overrides)
    assert ensure_sglang_api_keys(args) is False
    assert args.sglang_api_key is None and args.sglang_admin_api_key is None


def test_ensure_generates_keys_for_servers_registered_with_an_external_router():
    # slime still launches the servers and only registers them with the given router.
    args = _args(sglang_router_ip="10.0.0.1")
    assert ensure_sglang_api_keys(args) is True
    assert args.sglang_api_key and args.sglang_admin_api_key


def test_ensure_skips_when_sglang_has_no_such_fields():
    args = Namespace(rollout_external=False, sglang_router_ip=None)
    assert ensure_sglang_api_keys(args) is False
    assert not hasattr(args, "sglang_api_key")


# ---------------------------------------------------------------- attach / carry-over


def test_attach_adopts_the_retained_keys_when_the_new_driver_sets_none():
    retained = _args()
    ensure_sglang_api_keys(retained)
    incoming = _args()
    adopt_sglang_api_keys(retained, incoming)
    assert credentials_from_args(incoming) == credentials_from_args(retained)
    assert getattr(incoming, GENERATED_FLAG) is True


def test_attach_accepts_the_same_explicit_keys():
    retained = _args(sglang_api_key=K, sglang_admin_api_key=A)
    incoming = _args(sglang_api_key=K, sglang_admin_api_key=A)
    adopt_sglang_api_keys(retained, incoming)
    assert (incoming.sglang_api_key, incoming.sglang_admin_api_key) == (K, A)


def test_attach_rejects_a_different_key_and_does_not_leak_either_value():
    retained = _args(sglang_api_key=K, sglang_admin_api_key=A)
    incoming = _args(sglang_api_key="another-key")
    with pytest.raises(ValueError, match="cannot be re-keyed") as exc:
        adopt_sglang_api_keys(retained, incoming)
    assert K not in str(exc.value) and "another-key" not in str(exc.value)


def test_manager_gets_the_deployment_credentials_and_the_driver_args_stay_clean():
    serving_args = _args()
    ensure_sglang_api_keys(serving_args)

    class Deployment:
        credentials = credentials_from_args(serving_args)

    driver_args = _args()
    manager_args = with_serving_credentials(Namespace(**vars(driver_args)), Deployment())
    assert manager_args.sglang_api_key == serving_args.sglang_api_key
    assert manager_args.sglang_admin_api_key == serving_args.sglang_admin_api_key
    assert driver_args.sglang_api_key is None and driver_args.sglang_admin_api_key is None
    assert with_serving_credentials(_args(), None).sglang_api_key is None


def test_keys_are_excluded_from_the_retained_configuration():
    pytest.importorskip("ray")
    from slime.ray.training_recovery import retained_rollout_configuration

    configuration = retained_rollout_configuration(_args(sglang_api_key=K, sglang_admin_api_key=A))
    assert not any(is_secret_name(name) for name in configuration)
    assert GENERATED_FLAG not in retained_rollout_configuration(_args(**{GENERATED_FLAG: True}))


# ---------------------------------------------------------------- redaction


def test_redaction_hides_values_and_keeps_everything_else():
    values = {
        "sglang_api_key": K,
        "sglang_admin_api_key": A,
        "router_api_key": "r",
        "api-key": "x",
        "port": 1,
        "o": None,
    }
    redacted = redact_secrets_in_mapping(values)
    assert redacted["sglang_api_key"] == redacted["sglang_admin_api_key"] == redacted["router_api_key"] == REDACTED
    assert redacted["api-key"] == REDACTED
    assert redacted["port"] == 1
    assert K not in repr(redacted) and A not in repr(redacted)
    assert not is_secret_name("sglang_disable_api_key_generation") and not is_secret_name(GENERATED_FLAG)
    assert is_secret_name("router_control_plane_api_keys")
    assert redacted_vars(_args(sglang_api_key=K, sglang_admin_api_key=A))["sglang_admin_api_key"] == REDACTED
    # an unset key stays visibly unset
    assert redacted_vars(_args())["sglang_api_key"] is None


def test_command_echo_hides_key_values_and_nothing_else():
    command = f"python3 train.py --sglang-api-key {K} --sglang-admin-api-key={A} --lr 1e-6 --api-key {K} --rollout-num-gpus 4"
    shown = redact_command(command)
    assert K not in shown and A not in shown
    assert "--lr 1e-6" in shown and "--rollout-num-gpus 4" in shown
    assert shown.count(REDACTED) == 3
    assert redact_command("no flags here") == "no flags here"


# ---------------------------------------------------------------- cross-check against the installed SGLang

try:
    from sglang.srt.utils import auth as sglang_auth_module
    from sglang.srt.utils.auth import decide_request_auth
except Exception:  # not installed outside the image
    sglang_auth_module = None

needs_sglang = pytest.mark.skipif(sglang_auth_module is None, reason="sglang auth module not installed")

KEY_CONFIGS = {
    "both": SGLangKeys(K, A),
    "normal_only": SGLangKeys(api_key=K),
    "admin_only": SGLangKeys(admin_api_key=A),
}


def _level(name):
    return sglang_auth_module.AuthLevel(name)


def _decide(path, keys, authorization):
    level = route_auth_level(path)
    return decide_request_auth(
        method="POST",
        path=path,
        authorization_header=authorization,
        api_key=keys.api_key,
        admin_api_key=keys.admin_api_key,
        auth_level=_level("normal" if level == "open" else level),
    )


@needs_sglang
@pytest.mark.parametrize("config", sorted(KEY_CONFIGS))
@pytest.mark.parametrize("path", sorted(ROUTE_AUTH_LEVELS) + ["/health_generate"])
def test_what_slime_sends_is_accepted_by_sglang(config, path):
    keys = KEY_CONFIGS[config]
    if config != "both" and route_auth_level(path) == "admin_force":
        pytest.skip("admin_force routes need an admin key by design")
    headers = sglang_auth_headers(keys, path)
    assert _decide(path, keys, headers.get("Authorization")).allowed, (config, path)


@needs_sglang
@pytest.mark.parametrize("path", sorted(p for p, level in ROUTE_AUTH_LEVELS.items() if level != "normal"))
def test_sglang_rejects_the_normal_key_on_admin_routes_when_both_keys_are_set(path):
    keys = KEY_CONFIGS["both"]
    assert not _decide(path, keys, f"Bearer {K}").allowed
    assert _decide(path, keys, f"Bearer {A}").allowed


@needs_sglang
def test_sglang_rejects_the_admin_key_on_normal_routes():
    keys = KEY_CONFIGS["both"]
    assert not _decide("/generate", keys, f"Bearer {A}").allowed


@needs_sglang
def test_router_header_is_accepted_by_the_worker_and_its_absence_is_not():
    # The PD router forwards the client's Authorization to both legs; without it the worker answers 401.
    keys = KEY_CONFIGS["both"]
    assert _decide("/generate", keys, router_auth_headers(keys)["Authorization"]).allowed
    denied = _decide("/generate", keys, None)
    assert not denied.allowed and denied.error_status_code == 401


@needs_sglang
def test_admin_force_routes_are_forbidden_without_an_admin_key():
    # Without an admin key on the server, SGLang rejects admin_force routes with 403.
    decision = _decide("/release_memory_occupation", SGLangKeys(), None)
    assert not decision.allowed and decision.error_status_code == 403


@needs_sglang
def test_route_table_matches_the_levels_sglang_declares():
    """Skipped when the installed SGLang has no route -> level table (levels set only by route decorators)."""
    levels = getattr(sglang_auth_module, "AUTH_LEVELS", None)
    if levels is None:
        table_path = Path(sglang_auth_module.__file__).with_name("auth_levels.json")
        if not table_path.exists():
            pytest.skip("this SGLang does not publish a route -> auth level table")
        levels = json.loads(table_path.read_text())
    levels = {path: getattr(level, "value", level) for path, level in levels.items()}
    # Routes slime's patches add to auth_levels.json are absent on an unpatched SGLang.
    patched_in = {"/post_process_weights", "/pull_weights"}
    drift = {
        path: (ours, levels.get(path, "normal"))
        for path, ours in ROUTE_AUTH_LEVELS.items()
        if not (path in patched_in and path not in levels) and ours != levels.get(path, "normal")
    }
    assert not drift, f"slime's route table disagrees with SGLang (slime, sglang): {drift}"
