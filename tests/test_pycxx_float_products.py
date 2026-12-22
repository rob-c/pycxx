"""``a * b`` of an untyped factor and a ``float`` is C++'s product, not Python's.

C++'s usual arithmetic conversions make an integer factor of a ``float`` a ``float``, so
``*i * 0.1f`` of an ``int`` is a ``float`` product. Where the translation could not name the
other factor's type - a library's call, a pointer into what a library's object holds - it
writes ``float_product``, which the run answers by C++'s rule: an integer factor is a
``float``, a ``double`` factor is a ``double``. Python's own ``int * float`` is a
``double``, and its last digits differ, which is what ntuple_processor_join's
``EXPECT_EQ(*i * 0.1f, *a)`` reads.
"""

from __future__ import annotations

import re
from numbers import Integral, Real

import numpy as np

from pycxx import translate
from pycxx.dialect import Dialect
from pycxx.std.arith import f32, float_product

#: A library whose objects a program holds pointers into, whose reads' types the translation
#: does not know - so ``*h.Read()`` is a value of no named type.
LIB = Dialect(
    name="lib",
    translator="lib-translator",
    class_pattern=re.compile(r"^Lib[A-Z]\w*$"),
    type_namespaces=frozenset({"Lib"}),
    host="LIB",
    host_namespace="Lib",
    runtime="lib_runtime",
    runtime_names=frozenset(),
)


def test_an_integer_factor_of_a_float_is_a_float_product() -> None:
    """``6 * 0.1f`` is ``float32(0.6)`` - C++ converts the 6 - where Python's product of an
    int and a float is a double, 0.60000000894069672."""
    assert float_product(6, f32(0.1)) == 0.60000002384185791015625
    assert float_product(f32(0.1), 6) == 0.60000002384185791015625
    assert float_product(np.int32(6), f32(0.1)) == 0.60000002384185791015625


def test_a_double_factor_stays_double_as_python_keeps_one() -> None:
    """A factor that is a Python float and no integer is a ``double``, which C++ multiplies
    a ``float`` by to a ``double`` - the product is not rounded to single precision."""
    assert float_product(0.1, f32(0.5)) == 0.1 * f32(0.5)


def test_a_factor_with_its_own_operator_keeps_it() -> None:
    """What is neither number is multiplied by its own ``operator*``, as C++ called it."""

    class Scaled:
        def __rmul__(self, other):
            return f"scaled by {other}"

    assert float_product(0.5, Scaled()) == "scaled by 0.5"


def test_an_untyped_factor_times_a_float_is_written_as_the_runtime_product() -> None:
    """``*h.Read() * 0.1f`` of a pointer the translation cannot type is ``float_product``:
    the alternative is Python's double product, which is a hair smaller than C++'s."""
    python = translate(
        """
        void p(LibHolder &h) { float a = *h.Read() * 0.1f; }
        """,
        "p.C",
        LIB,
    )
    assert "float_product(deref(h.Read()), f32(0.1))" in python


def test_two_typed_factors_are_the_product_written_out() -> None:
    """The typed product is still ``f32(a * b)``, or the double product where both are
    doubles: the runtime call is only for the factor whose type is not known."""
    python = translate(
        """
        void p(int i, float f, double d) { float a = i * f; double b = d * d; }
        """,
        "p.C",
    )
    assert "f32(i * f)" in python
    assert "b = d * d" in python
    assert "float_product" not in python


def test_the_numbers_a_multiply_add_fuses_are_the_ones_pythons_own_rule_names() -> None:
    """``fmuladd_any`` fuses a product of numbers whose type it could not name, and only
    those: three ``Real``s, one of the factors not a whole number. Two integers multiply as
    integers, and an object multiplies by its own operator. The fast path - Python's own
    ``float``, ``int`` and ``bool``, decided without asking the ABCs - must answer what the
    rule answers for every one of them, and for the numbers that are not Python's own."""
    from fractions import Fraction

    from pycxx.runtime.contraction import _doubles

    def the_rule(a, b, c) -> bool:
        if not (isinstance(a, Real) and isinstance(b, Real) and isinstance(c, Real)):
            return False
        return not (isinstance(a, Integral) and isinstance(b, Integral))

    numbers = [0.5, 2.0, -0.0, 3, True, False, Fraction(1, 3), np.float64(0.25), np.int64(2)]
    for a in numbers:
        for b in numbers:
            for c in numbers:
                assert _doubles(a, b, c) == the_rule(a, b, c), (a, b, c)

    class Own:
        """A number with arithmetic of its own, which is no number to C++ either."""

        def __mul__(self, other):
            return self

        def __add__(self, other):
            return self

    assert not _doubles(Own(), 2.0, 3.0), "an object's own operators are not fused"
