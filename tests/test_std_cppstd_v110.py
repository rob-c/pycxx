"""Tests for std::getenv and descriptor-bound member function templates."""

from __future__ import annotations

import pytest

from pycxx.std.objects import function_template
from pycxx.std.stdlib import getenv


def test_getenv_reads_and_returns_none_for_missing_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYCPPSTD_TEST_VAR", "hello")
    assert getenv("PYCPPSTD_TEST_VAR") == "hello"
    monkeypatch.delenv("PYCPPSTD_TEST_VAR")
    assert getenv("PYCPPSTD_TEST_VAR") is None


def test_function_template_binds_as_a_method_and_stays_subscriptable() -> None:
    class Box:
        def __init__(self, scale: int) -> None:
            self.scale = scale

        @function_template
        def get(self, x: int) -> int:
            return self.scale * x

        @staticmethod
        def _tag(x: int) -> int:
            return x + 1

        tag = function_template(_tag)

    box = Box(3)
    assert box.get(4) == 12
    assert box.get["int"](5) == 15
    assert Box.get["int"](box, 6) == 18
    assert box.tag["double"](7) == 8
