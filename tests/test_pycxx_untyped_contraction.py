"""A multiply-add the translation cannot type is fused when it runs, if it is one of numbers.

Clang contracts ``a * b + c`` of floating operands, and it always knows what the operands
are. The translation does not when one of them comes from a call whose result is written
nowhere it reads - a library's, or a template parameter's. Such a sum is ``fmuladd_any``,
which looks at its operands when it runs: numbers with a floating one among the factors are
fused, as clang would have fused them, and anything else is multiplied and added exactly as
it was written.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from pycxx import run_source, translate
from pycxx.runtime import fmuladd, fmuladd_any
from pycxx.runtime.contraction import FORMS
from pycxx.std import contraction

#: ROOT's own test of a histogram's bins, in small: a weight worked out where the index is an
#: integer the translation knows, and again where it is whatever a template's parameter gives.
PROGRAM = r"""
struct Index { unsigned long v; unsigned long get() const { return v; } };
template <class T> double weight(T index) { return 0.1 + index.get() * 0.03; }
int agreeing() {
   int agree = 0;
   for (unsigned long i = 0; i < 20; i++) {
      double filled = 0.1 + i * 0.03;
      if (filled == weight(Index{i})) agree++;
   }
   return agree;
}
"""


def _python(body: str, declarations: str = "double c;") -> str:
    source = f"{declarations}\ntemplate <class T> void f(T x, T y) {{ {body} }}\n"
    return translate(source, "f.C")


@pytest.mark.parametrize("fuses", [True, False])
def test_the_same_sum_typed_and_untyped_is_the_same_number(monkeypatch, fuses: bool) -> None:
    """Fused in one place and not in the other, eleven hundredths of thirty differ in the
    last bit - which is how ROOT's test of ``RHistEngine::Convert`` failed on arm64."""
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    assert run_source(PROGRAM, "agreeing.cxx") == 20


def test_each_shape_of_an_untyped_multiply_add_is_one_call_told_its_shape() -> None:
    assert "c = fmuladd_any(x.get(), 0.03, c)" in _python("c = x.get() * 0.03 + c;")
    assert 'd = fmuladd_any(x.get(), 0.03, d, "c+a*b")' in _python(
        "double d = 0; d = d + x.get() * 0.03;"
    )
    assert 'd = fmuladd_any(x.get(), y.get(), d, "c-a*b")' in _python(
        "double d = 0; d = d - x.get() * y.get();"
    )
    assert 'c = fmuladd_any(x.get(), 0.5, c, "a*b-c")' in _python("c = x.get() * 0.5 - c;")
    assert 'c = fmuladd_any(x.get(), 0.5, c, "-(a*b)+c")' in _python("c = -(x.get() * 0.5) + c;")
    assert 'd = fmuladd_any(x.get(), 0.5, d, "c--(a*b)")' in _python(
        "double d = 0; d = d - -(x.get() * 0.5);"
    )


def test_what_is_written_first_is_worked_out_first() -> None:
    """What ``x.get()`` does may change a global, an element or what another call gives - and
    clang, going from left to right, has read the one before the product by then."""
    assert 'c = fmuladd_any(c=c, a=x.get(), b=0.5, form="c+a*b")' in _python(
        "c = c + x.get() * 0.5;"
    )
    made = _python("double d = y.get() - x.get() * 0.5;")
    assert 'd = fmuladd_any(c=y.get(), a=x.get(), b=0.5, form="c-a*b")' in made
    made = _python("double d = c[1] + x.get() * 0.5;", "double c[2];")
    assert "fmuladd_any(c=c[1], a=x.get(), b=0.5" in made


@pytest.mark.parametrize("fuses", [True, False])
def test_the_calls_of_a_multiply_add_are_made_from_left_to_right(monkeypatch, fuses: bool) -> None:
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    source = """
    int turn = 0;
    double next() { return ++turn; }
    template <class T> double loose(T n) { return n() - n() * 10; }
    int order() {
       double added = next() + next() * 10;      // 1 + 2 * 10
       double taken = next() - next() * 10;      // 3 - 4 * 10
       double after = next() * 10 + next();      // 5 * 10 + 6
       double untyped = loose(next);             // 7 - 8 * 10
       double global = 0.5;
       global += next() * 10;                    // 9 * 10
       return added == 21 && taken == -37 && after == 56 && untyped == -73 && global == 90.5;
    }
    """
    assert run_source(source, "order.cxx") == 1


def test_a_product_known_to_be_a_double_is_fused_into_an_addend_that_is_not_known() -> None:
    assert "c = fmuladd_any(c, 0.5, x.get())" in _python("c = c * 0.5 + x.get();")
    assert "c = fmuladd_any(x.get(), 2, y.get())" in _python("c = x.get() * 2 + y.get();")


def test_an_untyped_product_is_fused_into_a_variable_that_is_a_number() -> None:
    assert 'c = fmuladd_any(x.get(), 0.5, c, "c+a*b")' in _python("c += x.get() * 0.5;")
    assert 'c = fmuladd_any(x.get(), 0.5, c, "c-a*b")' in _python("c -= x.get() * 0.5;")


def test_a_variable_that_may_be_an_object_keeps_its_own_compound_assignment() -> None:
    """``x.total += ...`` of an object adds in place; stored anew it would be another object."""
    assert "x.total += y.get() * 0.5" in _python("x.total += y.get() * 0.5;")


def test_what_cannot_be_a_double_multiply_add_is_written_as_it_was() -> None:
    #: ``f`` is a ``float`` and ``x.get()`` no named type, so the product is the one C++
    #: makes of a float and whatever the call gave: ``float_product`` rounds it to single
    #: precision where the value turns out to be an integer, which ``f * x.get()`` in Python
    #: would make a double. It is no fused multiply-add either way.
    assert "c = float_product(f, x.get()) + c" in _python("c = f * x.get() + c;",
                                                         "double c; float f;")
    assert "x.get() + i * j" in _python("c = x.get() + i * j;", "double c; int i, j;")
    assert "c = 2.0 * 3.0 + x.get()" in _python("c = 2.0 * 3.0 + x.get();")
    assert "fmuladd" not in _python("c = (x.get() + c) * 0.5;")
    assert "fmuladd" not in _python("p = p + x.get() * 2;", "double c; const char *p;")
    assert "fmuladd" not in _python("V v; v * 2.0 + x.get();", "double c; struct V { int n; };")


@pytest.mark.parametrize("fuses", [True, False])
def test_numbers_with_a_floating_factor_are_fused_where_the_machine_fuses(
    monkeypatch, fuses: bool
) -> None:
    monkeypatch.setattr(contraction, "CONTRACTS", fuses)
    separate = 0.1 + 11 * 0.03
    fused = float(Fraction(11) * Fraction(0.03) + Fraction(0.1))
    assert (fused, separate) == (0.43, 0.42999999999999994)
    expected = fused if fuses else separate
    assert fmuladd_any(11, 0.03, 0.1, "c+a*b") == expected
    assert fmuladd_any(np.int64(11), 0.03, 0.1, "c+a*b") == expected
    assert fmuladd_any(np.float32(11), np.float64(0.03), 0.1) == expected
    assert fmuladd_any(0.03, 11, 0.1) == expected


@pytest.mark.parametrize("form", sorted(FORMS))
def test_each_shape_folds_its_signs_into_the_fused_operands_as_clang_does(
    monkeypatch, form: str
) -> None:
    """Rounded once, each shape is the exact sum rounded - and where the product and the
    addend cancel, which one sign of the addend makes them do, that is not what rounding the
    product first gives."""
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    a, b = 0.1, 0.3
    separate = []
    for c in (0.03, -0.03):
        exact = eval(form, {"a": Fraction(a), "b": Fraction(b), "c": Fraction(c)})
        assert fmuladd_any(a, b, c, form) == float(exact)
        separate.append(eval(form, {"a": a, "b": b, "c": c}) == float(exact))
    assert sorted(separate) == [False, True]


@pytest.mark.parametrize("form", sorted(FORMS))
def test_integers_are_multiplied_and_added_as_integers_in_each_shape(form: str) -> None:
    made = fmuladd_any(3, 4, 5, form)
    assert made == eval(form, {"a": 3, "b": 4, "c": 5})
    assert type(made) is int
    assert type(fmuladd_any(np.int64(3), np.int64(4), 5.0, form)) is not float


def test_operands_that_are_not_numbers_use_their_own_operators_in_the_order_written() -> None:
    assert fmuladd_any("ab", 2, "c") == "ababc"
    assert fmuladd_any("ab", 2, "c", "c+a*b") == "cabab"
    assert fmuladd_any([1], 2, [0], "c+a*b") == [0, 1, 1]
    assert fmuladd_any(2.0, 3.0, 1j) == 6 + 1j
    assert fmuladd_any(np.array([1.0, 2.0]), 2.0, 1.0, "c-a*b").tolist() == [-1.0, -3.0]


def test_the_typed_call_is_what_the_untyped_one_makes_of_three_doubles(monkeypatch) -> None:
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    assert fmuladd_any(0.1, 0.3, -0.03) == fmuladd(0.1, 0.3, -0.03) != 0.1 * 0.3 + -0.03
    assert fmuladd_any(0.1, 0.3, 0.03, "a*b-c") == fmuladd(0.1, 0.3, -0.03)
    assert fmuladd_any(0.1, 0.3, 0.03, "c-a*b") == fmuladd(-0.1, 0.3, 0.03)
    assert fmuladd_any(True, 0.5, 1.0) == 1.5
