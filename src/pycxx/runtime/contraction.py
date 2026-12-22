"""``a * b + c`` as the translation calls it: fused where the machine's compiler fuses it.

:func:`fmuladd` and :func:`fmuladdf` are for operands the translation typed: floating numbers,
which clang contracts. :func:`fmuladd_any` is for the ones it could not - a library's call is
among them, and what that returns is not written anywhere the translation reads. C++ knew:
had they been numbers with a floating one among the factors, the product was a ``double`` and
clang fused it; had one been an object, its own operators were called. So the call looks at
what it was given when it runs, and does the one or the other.
"""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any

from pycxx.std.contraction import fmuladd as fmuladd
from pycxx.std.contraction import fmuladdf as fmuladdf

__all__ = ["fmuladd", "fmuladd_any", "fmuladdf"]

#: Each shape an untyped multiply-add is written in, as: whether its product is negated,
#: whether the product is the first operand, and whether the second operand is subtracted.
FORMS = {
    "a*b+c": (False, True, False),
    "a*b-c": (False, True, True),
    "c+a*b": (False, False, False),
    "c-a*b": (False, False, True),
    "-(a*b)+c": (True, True, False),
    "-(a*b)-c": (True, True, True),
    "c+-(a*b)": (True, False, False),
    "c--(a*b)": (True, False, True),
}


#: Python's own number types, each of which is a ``Real``: a multiply-add of three of them
#: is answered here rather than by asking the ABCs, which costs a fill loop the time the
#: fusion saves. The whole numbers among them are the ones two factors both being of keeps
#: the product an integer.
_OWN_REALS = (float, int, bool)
_OWN_WHOLES = (int, bool)


def _doubles(a: Any, b: Any, c: Any) -> bool:
    """Are these three numbers whose product C++ makes a ``double`` of - one factor at least
    a floating one? Two integers multiply as integers, and nothing but numbers is fused."""
    if type(a) is float and type(b) is float and type(c) is float:
        return True
    if type(a) in _OWN_REALS and type(b) in _OWN_REALS and type(c) in _OWN_REALS:
        return not (type(a) in _OWN_WHOLES and type(b) in _OWN_WHOLES)
    if not (isinstance(a, Real) and isinstance(b, Real) and isinstance(c, Real)):
        return False
    return not (isinstance(a, Integral) and isinstance(b, Integral))


def _written(a: Any, b: Any, c: Any, negated: bool, first: bool, subtract: bool) -> Any:
    """The operands multiplied and added as the program wrote them, each by its own operators:
    the product on the side it was on, so that a pointer moved along or a string added to is
    still the left operand of its ``+``."""
    product = -(a * b) if negated else a * b
    if first:
        return product - c if subtract else product + c
    return c - product if subtract else c + product


def fmuladd_any(a: Any, b: Any, c: Any, form: str = "a*b+c") -> Any:
    """The multiply-add of ``a * b`` and ``c``, written in the shape ``form`` names, of
    operands the translation could not type.

    Numbers with a floating one among the factors are what clang contracts, so they are
    :func:`fmuladd`'s - the signs folded into the operands as clang folds them: ``a * b - c``
    is ``fmuladd(a, b, -c)`` and ``c - a * b`` is ``fmuladd(-a, b, c)``. Anything else is
    multiplied and added as it was written.
    """
    negated, first, subtract = FORMS[form]
    if not _doubles(a, b, c):
        return _written(a, b, c, negated, first, subtract)
    factor = -float(a) if negated != (subtract and not first) else float(a)
    return fmuladd(factor, float(b), -float(c) if subtract and first else float(c))
