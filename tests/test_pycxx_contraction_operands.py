"""The operands of a fused multiply-add, written as the type C++ converts them to.

``1 + rnd.Rndm() * 1000.`` is a ``double`` sum, so C++ converts its whole-number operand to a
``double`` before the one rounding the fusion makes. The translation wrote it as the ``int``
the program spelled, and the runtime's fused call - handed a number it must convert - took
its path for operands of no known type, five times the cost of the call three doubles are.
A whole number written out is now the ``double`` it is there; a variable's value, whose type
the whole-number conversion would have to be a call for, is left as it was written.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate
from pycxx.std.contraction import fmuladd


def _python(body: str, declarations: str = "double c, x;") -> str:
    source = f"{declarations}\ntemplate <class T> void f(T y) {{ {body} }}\n"
    return translate(source, "f.C")


@pytest.mark.parametrize(
    ("body", "call"),
    [
        ("c = 1 + x * 1000.0;", "c = fmuladd(x, 1000.0, 1.0)"),
        ("c = x * 2 + 1;", "c = fmuladd(x, 2.0, 1.0)"),
        ("c = c + x * 2;", "c = fmuladd(x, 2.0, c)"),
        ("c = 1 - x * 0.5;", "c = fmuladd(-x, 0.5, 1.0)"),
        ("c = -1 + x * 0.5;", "c = fmuladd(x, 0.5, -1.0)"),
    ],
)
def test_a_whole_number_written_out_is_the_double_the_sum_converts_it_to(
    body: str, call: str
) -> None:
    assert call in _python(body)


def test_a_whole_number_the_program_holds_is_left_as_it_was_written() -> None:
    """A variable's value is converted where it stands, which is a call the sum need not make:
    the fused call converts it itself, once, when it runs."""
    assert "c = fmuladd(x, 0.5, i)" in _python("c = i + x * 0.5;", "double c, x; int i;")


def test_a_float_sum_keeps_the_whole_number_it_was_written_with() -> None:
    """``fmuladdf`` rounds a float sum, and reads a whole number operand for what it is."""
    assert "c = fmuladdf(x, f32(0.5), 1)" in _python("c = 1 + x * 0.5f;", "float c, x;")


def test_the_number_a_whole_number_operand_gives_is_the_fused_one() -> None:
    """A whole number converted before the call and inside it are the same ``double``, so the
    sum is bit for bit what the fusion of three doubles makes of it."""
    source = """
    double weighed(double x)
    {
       double total = 0.0;
       for (int i = 0; i < 4; ++i) total = total + (1 + x * 1000.);
       return total;
    }
    """
    total = 0.0
    for _ in range(4):
        total = total + fmuladd(0.42, 1000.0, 1.0)
    assert run_source(source, "weighed.cxx", (0.42,)) == total
