"""The compiler's bit builtins, and ``std::isnormal``, as a translated program calls them.

ROOT's own column elements reach for the compiler's ``__builtin_clz`` and
``__builtin_ctz`` to count the zeroes of a quantised value, and for ``std::isnormal`` to
say that a quantised column's range is a number the machine holds all its precision in.
The counts are C's: a 32-bit ``unsigned int`` for ``clz`` and ``ctz``, a 64-bit one for
their ``ll`` forms, and the whole width for zero, which C leaves undefined.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate
from pycxx.runtime import (
    __builtin_clz,
    __builtin_clzll,
    __builtin_ctz,
    __builtin_ctzll,
    isnormal,
)


@pytest.mark.parametrize(
    ("count", "value", "expected"),
    [
        (__builtin_clz, 1, 31),
        (__builtin_clz, 0x80000000, 0),
        (__builtin_clz, 0xFFFFFFFF, 0),
        (__builtin_clz, 0, 32),
        (__builtin_clzll, 1, 63),
        (__builtin_clzll, 1 << 63, 0),
        (__builtin_clzll, 0, 64),
        (__builtin_ctz, 8, 3),
        (__builtin_ctz, 1, 0),
        (__builtin_ctz, 0, 32),
        (__builtin_ctzll, 1 << 40, 40),
        (__builtin_ctzll, 0, 64),
    ],
)
def test_the_zeroes_a_value_has_are_counted_in_the_width_c_asks_of(count, value, expected):
    assert count(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1.0, True), (-2.5, True), (0.0, False), (5e-324, False), (1e-320, False),
     (float("inf"), False), (float("nan"), False)],
)  # fmt: skip
def test_a_normal_number_is_neither_zero_nor_subnormal_nor_infinite(value, expected):
    assert isnormal(value) is expected


def test_a_translated_program_calls_the_compiler_builtins_and_isnormal_by_their_names():
    """The names are the runtime's, so the translation writes them bare - ``std::isnormal``
    as ``isnormal``, as the standard's ``std::sqrt`` is written."""
    emitted = translate(
        "void f() { unsigned int x = 8; double v = 1.0; bool n = std::isnormal(v);"
        " int a = __builtin_clz(x); int b = __builtin_ctz(x); }",
        "builtins.C",
    )
    assert "isnormal(v)" in emitted
    assert "__builtin_clz(x)" in emitted
    assert "__builtin_ctz(x)" in emitted
    assert "ROOT.__builtin" not in emitted
    assert "std.isnormal" not in emitted


def test_a_translated_program_that_counts_zeroes_runs(capsys: pytest.CaptureFixture[str]) -> None:
    run_source(
        '#include <cstdio>\nvoid f() { __builtin_clz(1); }',
        "builtins_run.C",
    )
