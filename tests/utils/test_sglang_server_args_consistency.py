"""Normal engine launches must surface engine-side overrides of explicitly passed sglang args.

External launches already assert on such mismatches (see
SGLangEngine._sanity_check_server_args); these tests pin the warning-level
equivalent for normal (in-process) launches.
"""

import logging
from argparse import Namespace
from unittest.mock import Mock

import pytest

from slime.backends.sglang_utils import sglang_engine

NUM_GPUS = 0

EXPECTED_ARGS = {"max_total_tokens": 65536, "model_path": "/model"}


def make_engine(
    monkeypatch,
    server_info,
    *,
    node_rank=0,
    explicit_cli_args=(),
    overrides=None,
    server_info_error=None,
):
    engine = sglang_engine.SGLangEngine(
        Namespace(sglang_python_executable=None, sglang_explicit_cli_args=set(explicit_cli_args)),
        rank=0,
        sglang_overrides=overrides,
    )
    engine.node_rank = node_rank
    engine.server_host = "127.0.0.1"
    engine.server_port = 30000
    get_info = Mock(return_value=server_info, side_effect=server_info_error)
    monkeypatch.setattr(sglang_engine, "get_server_info", get_info)
    return engine, get_info


def test_warns_when_engine_overrides_explicitly_passed_arg(monkeypatch, caplog):
    engine, _ = make_engine(
        monkeypatch,
        {"max_total_tokens": 262144, "model_path": "/model"},
        explicit_cli_args=["sglang_max_total_tokens", "sglang_model_path"],
    )

    with caplog.at_level(logging.WARNING):
        engine._warn_overridden_server_args(EXPECTED_ARGS)

    assert any(
        "--sglang-max-total-tokens: passed 65536, engine reports 262144" in record.getMessage()
        for record in caplog.records
    )


def test_no_warning_when_engine_keeps_explicit_args(monkeypatch, caplog):
    engine, get_info = make_engine(
        monkeypatch,
        dict(EXPECTED_ARGS),
        explicit_cli_args=["sglang_max_total_tokens"],
    )

    with caplog.at_level(logging.WARNING):
        engine._warn_overridden_server_args(EXPECTED_ARGS)

    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
    get_info.assert_called_once()


def test_check_is_skipped_when_server_info_is_unavailable(monkeypatch, caplog):
    engine, _ = make_engine(
        monkeypatch,
        None,
        explicit_cli_args=["sglang_max_total_tokens"],
        server_info_error=RuntimeError("server not up yet"),
    )

    with caplog.at_level(logging.DEBUG):
        engine._warn_overridden_server_args(EXPECTED_ARGS)

    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_check_is_skipped_on_non_zero_node_rank(monkeypatch):
    engine, get_info = make_engine(
        monkeypatch,
        {"max_total_tokens": 262144},
        node_rank=1,
        explicit_cli_args=["sglang_max_total_tokens"],
    )

    engine._warn_overridden_server_args(EXPECTED_ARGS)

    get_info.assert_not_called()


def test_fields_known_to_be_adjusted_are_not_reported(monkeypatch, caplog):
    engine, _ = make_engine(
        monkeypatch,
        {"mem_fraction_static": 0.9},
        explicit_cli_args=["sglang_mem_fraction_static"],
    )

    with caplog.at_level(logging.WARNING):
        engine._warn_overridden_server_args({"mem_fraction_static": 0.85})

    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_yaml_override_fields_are_checked_too(monkeypatch, caplog):
    engine, _ = make_engine(
        monkeypatch,
        {"max_total_tokens": 262144},
        overrides={"max-total-tokens": 65536},
    )

    with caplog.at_level(logging.WARNING):
        engine._warn_overridden_server_args({"max_total_tokens": 65536})

    assert any(
        "--sglang-max-total-tokens: passed 65536, engine reports 262144" in record.getMessage()
        for record in caplog.records
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
