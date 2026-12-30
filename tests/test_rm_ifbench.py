"""CPU tests for IFBench metadata alignment without cloning the optional grader."""

import os
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

NUM_GPUS = 0


@pytest.fixture
def build_example(monkeypatch):
    # Importing the adapter normally prepares a sibling IFBench checkout.
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setitem(sys.modules, "evaluation_lib", SimpleNamespace(InputExample=SimpleNamespace))
    return runpy.run_module("slime.rollout.rm_hub.ifbench")["_build_input_example"]


@pytest.mark.unit
@pytest.mark.parametrize("blank", [None, "", "  "])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_skip_instruction_with_its_own_kwargs(build_example, blank, position):
    ids = [" first ", "second"]
    kwargs = [{"count": 2, "unused": None}, {"word": "blue"}]
    ids.insert(position, blank)
    kwargs.insert(position, {"discard": True})

    example = build_example({"instruction_id_list": ids, "kwargs": kwargs})

    assert example.instruction_id_list == ["first", "second"]
    assert example.kwargs == [{"count": 2}, {"word": "blue"}]


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ([{"count": 1}, {"count": 2}], [{"count": 1}, {"count": 2}]),
        ([{"count": 1}], [{"count": 1}, {"count": 1}]),
        ({"count": 1}, [{"count": 1}, {"count": 1}]),
    ],
)
def test_keep_compact_or_shared_kwargs(build_example, kwargs, expected):
    example = build_example({"instruction_id_list": [None, "first", "second"], "kwargs": kwargs})
    assert example.kwargs == expected


@pytest.mark.unit
def test_all_blank_instructions(build_example):
    assert build_example({"instruction_id_list": [None, " "]}) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
