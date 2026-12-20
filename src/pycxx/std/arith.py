"""C's arithmetic where Python's differs: division, remainder, conversions and wrapping.

``7 / 2`` is ``3`` in C and ``3.5`` in Python, and ``-7 / 2`` is ``-3`` in C
where Python's ``//`` gives ``-4``: C truncates toward zero. ``-7 % 2`` is
``-1`` in C, ``1`` in Python. An ``unsigned int`` wraps at 2^32, an ``int``
stored from ``3.9`` is ``3``, a ``float`` keeps 24 bits of mantissa. The
translator writes these helpers where the types say C and Python part ways,
and :func:`div` where it cannot tell: that one decides by what it is given.
"""

from __future__ import annotations

import math
from typing import Any as Any

import numpy as np

__all__ = [
    "fdiv",
    "idiv",
    "imod",
    "div",
    "mod",
    "to_int",
    "f32",
    "float_product",
    "wrap",
    "u8",
    "u16",
    "u32",
    "u64",
    "i8",
    "i16",
    "i32",
    "i64",
    "comma",
    "c_exit",
    "cassert",
]


def _integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer))


def idiv(a: Any, b: Any) -> int:
    """``a / b`` for two integers, truncated toward zero as C does."""
    a, b = int(a), int(b)
    if b == 0:
        raise ZeroDivisionError("integer division by zero, which C++ leaves undefined")
    quotient = abs(a) // abs(b)
    return int(quotient if (a < 0) == (b < 0) else -quotient)


def imod(a: Any, b: Any) -> int:
    """``a % b`` for two integers, with the sign of ``a`` as C gives it."""
    a, b = int(a), int(b)
    return int(a - b * idiv(a, b))


def fdiv(a: Any, b: Any) -> Any:
    """``a / b`` in floating point, as C's IEEE arithmetic does it: by zero, an infinity of
    the quotient's sign, or NaN for ``0 / 0``, where Python raises."""
    try:
        return a / b
    except ZeroDivisionError:
        numerator = float(a)
        if numerator == 0 or math.isnan(numerator):
            return math.nan
        return math.copysign(math.inf, numerator) * math.copysign(1.0, float(b))


def div(a: Any, b: Any) -> Any:
    """``a / b`` when the types were not known: integral if both are, as C would."""
    if _integer(a) and _integer(b):
        return idiv(a, b)
    return fdiv(a, b)


def mod(a: Any, b: Any) -> Any:
    """``a % b`` when the types were not known."""
    if _integer(a) and _integer(b):
        return imod(a, b)
    return math.fmod(a, b)


def to_int(value: Any) -> int:
    """A value stored into an integer: truncated toward zero, as C converts."""
    if isinstance(value, str):
        return ord(value[:1] or "\0")
    if isinstance(value, (int, np.integer)):
        # What a translated loop stores, nearly every time: no float() to ask about it.
        return int(value)
    if hasattr(value, "__index__"):  # a class's ``operator int()``
        return int(value)
    number = float(value)
    if not math.isfinite(number):
        raise OverflowError(f"{number} does not fit in an integer, which C++ leaves undefined")
    return int(number)


def f32(value: Any) -> Any:
    """A value stored into a ``float``: rounded to single precision, handed back as a float -
    or an array of values, each rounded, as a fill loop written as arrays stores them."""
    if type(value) is not float and np.ndim(value):
        return np.asarray(value, dtype=np.float32).astype(np.float64)
    return float(np.float32(value))


def float_product(left: Any, right: Any) -> Any:
    """``a * b`` where one factor is a ``float`` and the other's type the translation could not
    name: C++'s usual arithmetic conversions make an integer factor a ``float``, so the
    product is one, while a ``double`` factor makes it a ``double`` - Python's own float,
    which the kit keeps a ``double`` as. An operand that is neither number keeps its own
    operator, which is what C++ called too.
    """
    if isinstance(left, (int, np.integer)) or isinstance(right, (int, np.integer)):
        return float(np.float32(float(left) * float(right)))
    return left * right


def wrap(value: Any, bits: int, signed: bool) -> int:
    """``value`` reduced to an integer ``bits`` wide, two's complement if ``signed``.

    A plain ``int`` - what a translated loop's running sum almost always is - skips
    :func:`to_int`'s questions, which cost more than the masking itself, and a number
    already in the type's range skips the masking, which leaves it as it is.
    """
    number = value if isinstance(value, (int, np.integer)) else to_int(value)
    if type(number) is not int:
        number = int(number)
    low = -(1 << (bits - 1)) if signed else 0
    if low <= number < (1 << bits) + low:
        return number
    number &= (1 << bits) - 1
    if signed and number >> (bits - 1):
        return number - (1 << bits)
    return number


def u8(value: Any) -> int:
    return wrap(value, 8, False)


def u16(value: Any) -> int:
    return wrap(value, 16, False)


def u32(value: Any) -> int:
    return wrap(value, 32, False)


def u64(value: Any) -> int:
    return wrap(value, 64, False)


def i8(value: Any) -> int:
    return wrap(value, 8, True)


def i16(value: Any) -> int:
    return wrap(value, 16, True)


def i32(value: Any) -> int:
    return wrap(value, 32, True)


def i64(value: Any) -> int:
    return wrap(value, 64, True)


def comma(*values: Any) -> Any:
    """C's comma operator: everything evaluated, left to right, and the last one's value."""
    return values[-1]


def c_exit(code: Any = 0) -> Any:
    """C's ``exit(code)``: the macro stops, with that status - or the process, in a ``fork``'s
    child, where unwinding would hand control back to whatever ran the test."""
    from . import unistd

    unistd.exit_process(code)


def cassert(condition: Any, *message: Any) -> None:
    """C's ``assert``: a failed one stops the macro, saying what was asserted."""
    if not condition:
        raise AssertionError("an assert in the macro failed")
