"""API-key handling for the SGLang servers slime launches.

SGLang >= 1.0 gives every HTTP route an auth level (``normal``, ``admin_optional``
or ``admin_force``) and takes two keys: ``api_key`` (K) and ``admin_api_key`` (A).
With both set, ``normal`` routes need K and every admin route needs A (K is
rejected). ``admin_force`` routes answer 403 when no A is configured at all, which
is why slime must set both keys on every server it starts.

This module is deliberately free of SGLang imports so it works with older
images, where both keys are simply None and no header is ever sent.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
from argparse import Namespace
from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

if TYPE_CHECKING:
    from slime.ray.serving import ServingDeployment

logger = logging.getLogger(__name__)

ADMIN_API_KEY_ENV = "SGLANG_ADMIN_API_KEY"
KEY_ARGS = ("sglang_api_key", "sglang_admin_api_key")
GENERATED_FLAG = "sglang_api_keys_generated"

# Auth level of every SGLang route slime calls, as of SGLang v1.0.0 (sglang/srt/utils/auth_levels.json).
# A route that is not listed is "normal", which is also SGLang's default.
# tests/utils/test_sglang_auth.py cross-checks this table against the installed SGLang.
ROUTE_AUTH_LEVELS = {
    # admin_force: needs A, and answers 403 when the server has no A.
    "/release_memory_occupation": "admin_force",
    "/resume_memory_occupation": "admin_force",
    "/update_weights_from_tensor": "admin_force",
    "/update_weights_from_distributed": "admin_force",
    "/update_weights_from_disk": "admin_force",
    "/init_weights_update_group": "admin_force",
    "/destroy_weights_update_group": "admin_force",
    "/weights_checker": "admin_force",
    "/pause_generation": "admin_force",
    "/continue_generation": "admin_force",
    "/start_profile": "admin_force",
    "/stop_profile": "admin_force",
    # admin_optional: needs A when A is set, else K when K is set. The slime patches add
    # /post_process_weights and /pull_weights to auth_levels.json at this level.
    "/flush_cache": "admin_optional",
    "/abort_request": "admin_optional",
    "/freeze_gc": "admin_optional",
    "/post_process_weights": "admin_optional",
    "/pull_weights": "admin_optional",
    # normal: needs K when K is set.
    "/generate": "normal",
    "/get_weight_version": "normal",
    "/v1/loads": "normal",
    "/server_info": "normal",
    "/get_server_info": "normal",
}

# SGLang lets these through without any key (prefix match).
OPEN_PATH_PREFIXES = ("/health", "/ready", "/metrics")


class SGLangKeys(NamedTuple):
    api_key: str | None = None
    admin_api_key: str | None = None


# What a call site may hold: the keys themselves, the slime args (``sglang_api_key`` /
# ``sglang_admin_api_key`` attributes, possibly unset on older SGLang), or nothing.
KeySource: TypeAlias = SGLangKeys | Namespace | None


def keys_from_args(args: Namespace | None) -> SGLangKeys:
    return SGLangKeys(getattr(args, "sglang_api_key", None), getattr(args, "sglang_admin_api_key", None))


def _normalize_path(path: str) -> str:
    path = path.split("?", 1)[0]
    return path if path.startswith("/") else "/" + path


def route_auth_level(path: str) -> str:
    """Auth level of ``path``: "open", "normal", "admin_optional" or "admin_force"."""
    path = _normalize_path(path)
    if path.startswith(OPEN_PATH_PREFIXES):
        return "open"
    return ROUTE_AUTH_LEVELS.get(path, "normal")


def sglang_auth_headers(keys: KeySource, path: str) -> dict[str, str]:
    """Authorization header for a call from slime to one SGLang worker route.

    ``keys`` is an ``SGLangKeys`` or the slime args. Returns ``{}`` when the
    route needs no key or the needed key is not configured.
    """
    if not isinstance(keys, SGLangKeys):
        keys = keys_from_args(keys)
    level = route_auth_level(path)
    if level == "open":
        return {}
    if level == "normal":
        token = keys.api_key
    else:
        # admin_optional with only K set accepts K, so fall back to it.
        token = keys.admin_api_key or keys.api_key
    return {"Authorization": f"Bearer {token}"} if token else {}


def router_auth_headers(keys: KeySource) -> dict[str, str]:
    """Authorization header for slime -> router data-plane calls (``/generate``).

    The router forwards the client's ``Authorization`` header to the worker and does not add
    the ``api_key`` the worker was registered with, so each request through the router must
    carry K. slime sends admin calls to the workers directly, never through the router.
    """
    if not isinstance(keys, SGLangKeys):
        keys = keys_from_args(keys)
    return {"Authorization": f"Bearer {keys.api_key}"} if keys.api_key else {}


def resolve_sglang_api_keys(args: Namespace) -> None:
    """Fill the keys from the environment and check them. No generation here.

    Runs in every driver's ``validate_args``. Generation is separate
    (``ensure_sglang_api_keys``) because only the process that creates the serving
    deployment may pick new keys; a restarted driver must adopt the existing ones.
    """
    if not any(hasattr(args, name) for name in KEY_ARGS):
        return  # the installed SGLang has no such fields
    if getattr(args, "sglang_admin_api_key", None) is None and (env := os.environ.get(ADMIN_API_KEY_ENV)):
        args.sglang_admin_api_key = env
    api_key, admin_api_key = keys_from_args(args)
    if api_key and admin_api_key and api_key == admin_api_key:
        raise ValueError(
            "--sglang-api-key and --sglang-admin-api-key must differ: SGLang rejects the normal key on admin routes."
        )


def ensure_sglang_api_keys(args: Namespace) -> bool:
    """Generate whichever key is missing; True if slime chose any.

    Call once, where the serving deployment is created (``ServingCluster``), never when
    attaching to an existing one. Does nothing when the installed SGLang has no such fields,
    when the user opted out, or with ``--rollout-external``: slime cannot choose keys for
    servers it did not start. A router given by ``--sglang-router-ip`` does not count, since
    slime still starts the servers and only registers them with it.
    """
    if not all(hasattr(args, name) for name in KEY_ARGS):
        return False
    if getattr(args, "sglang_disable_api_key_generation", False):
        return False
    if getattr(args, "rollout_external", False):
        return False
    generated = False
    for name in KEY_ARGS:
        if not getattr(args, name, None):
            setattr(args, name, secrets.token_urlsafe(32))
            generated = True
    # resolve_sglang_api_keys already rejects two equal explicit keys.
    assert args.sglang_api_key != args.sglang_admin_api_key
    setattr(args, GENERATED_FLAG, getattr(args, GENERATED_FLAG, False) or generated)
    return generated


def adopt_sglang_api_keys(retained: Namespace, incoming: Namespace) -> None:
    """Make a restarted driver use the keys the surviving servers were started with.

    A key the new driver did not set is taken from the retained deployment. A key it did
    set must equal the retained one: the servers cannot be re-keyed in place.
    """
    for name in KEY_ARGS:
        old, new = getattr(retained, name, None), getattr(incoming, name, None)
        if new is None:
            if hasattr(retained, name):
                setattr(incoming, name, old)
        elif new != old:
            raise ValueError(
                f"--{name.replace('_', '-')} differs from the key the retained serving deployment was started "
                "with; its servers cannot be re-keyed. Stop the serving session to use a new key."
            )
    setattr(incoming, GENERATED_FLAG, getattr(retained, GENERATED_FLAG, False))


def credentials_from_args(args: Namespace) -> dict[str, str | bool | None]:
    """The values a driver must copy from the serving deployment (see ``ServingCluster.deployment``)."""
    return {name: getattr(args, name) for name in (*KEY_ARGS, GENERATED_FLAG) if hasattr(args, name)}


def with_serving_credentials(args: Namespace, deployment: ServingDeployment | None) -> Namespace:
    """Put the deployment's keys on ``args`` (the caller's own copy) and return it."""
    for name, value in (getattr(deployment, "credentials", None) or {}).items():
        setattr(args, name, value)
    return args


REDACTED = "<redacted>"


_KEY_FLAG_VALUE = re.compile(r"(--[A-Za-z0-9_-]*api-key(?:[= ]+))(\S+)")


def redact_command(command: str) -> str:
    """``command`` with the value of every ``--...api-key`` flag hidden, for echoing it to a log."""
    return _KEY_FLAG_VALUE.sub(lambda match: match.group(1) + REDACTED, command)


def is_secret_name(name: str) -> bool:
    """True for names ending in ``api_key`` or ``api_keys``, such as ``sglang_admin_api_key``.

    Flags that only configure keys, such as ``sglang_disable_api_key_generation``, are not secrets.
    """
    return name.lower().replace("-", "_").endswith(("api_key", "api_keys"))


def redacted_vars(args: Namespace) -> dict[str, object]:
    """``vars(args)`` with every ``*api_key*`` value hidden, for logging and run configs."""
    return {name: (REDACTED if is_secret_name(name) and value else value) for name, value in vars(args).items()}


def redact_secrets_in_mapping(values: Mapping[str, object]) -> dict[str, object]:
    return {name: (REDACTED if is_secret_name(str(name)) and value else value) for name, value in values.items()}
