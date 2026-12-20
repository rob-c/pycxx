"""Two casts to one integer type compared are the numbers they came from.

ROOT's own bulk-read benchmarks compare ``(ULong64_t)value == (ULong64_t)expected`` of a
``short`` branch, and the two conversions are what a read of ten million entries pays for.
A conversion that gives a different number for each value it was given makes the comparison
of the converted numbers the same answer as the comparison of the values, so neither
conversion is made. A cast that *narrows* does not: ``(char)300`` and ``(char)556`` are both
44.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate

PROGRAM = r"""
typedef unsigned long long ULong64_t;
int same(short a, short b) { return (ULong64_t)a == (ULong64_t)b; }
int wider(short a, int b) { return (ULong64_t)a == (ULong64_t)b; }
int apart(short a, short b) { return (ULong64_t)a != (ULong64_t)b; }
int narrow(int a, int b) { return (char)a == (char)b; }
int decimals(double a, double b) { return (ULong64_t)a == (ULong64_t)b; }
int lesser(short a, short b) { return (ULong64_t)a < (ULong64_t)b; }
int ordered(int a, int b) { return a < b; }
"""


def test_a_pair_of_widening_casts_compares_the_values_they_were_given() -> None:
    """The two conversions are not made, and the comparison is the one C++ answers."""
    emitted = translate(PROGRAM, "compare.C")
    assert "return int(int(a) == int(b))" in emitted
    assert "return int(int(a) != int(b))" in emitted


def test_a_cast_of_a_wider_value_is_not_the_value() -> None:
    """``(char)a`` of an ``int`` truncates, so the two casts stay as they were."""
    emitted = translate(PROGRAM, "compare.C")
    assert "i8(a) == i8(b)" in emitted


def test_a_cast_of_a_decimal_is_not_the_value_it_came_from() -> None:
    """``(ULong64_t)3.7`` and ``(ULong64_t)3.2`` are one number, so the casts stay."""
    emitted = translate(PROGRAM, "compare.C")
    assert "u64(a) == u64(b)" in emitted


def test_an_order_is_not_the_order_of_the_values() -> None:
    """``(ULong64_t)-3 < (ULong64_t)2`` is false where ``-3 < 2`` is true: only ``==`` and
    ``!=`` of numbers no two values share are the values' own."""
    emitted = translate(PROGRAM, "compare.C")
    assert "u64(a) < u64(b)" in emitted


def test_the_comparison_answers_what_the_casts_answered(capsys: pytest.CaptureFixture[str]) -> None:
    """Run it: a negative value converted to an unsigned one compares as it did before."""
    run_source(
        r"""
#include <cstdio>
typedef unsigned long long ULong64_t;
int run() {
   short a = -3, b = -3, c = 2;
   printf("%d %d %d\n", (ULong64_t)a == (ULong64_t)b, (ULong64_t)a == (ULong64_t)c,
          (ULong64_t)a != (ULong64_t)c);
   return 0;
}
""",
        "run.C",
    )
    assert capsys.readouterr().out == "1 0 1\n"
