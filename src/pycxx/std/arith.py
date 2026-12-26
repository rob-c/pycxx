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
import struct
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
    """``a / b`` for two integers, truncated toward zero as C does.

    Two plain ``int``s - what a loop's counter and its stride nearly always are - take
    Python's floor division and, where that rounded away from zero with a remainder left
    over, one step back: ``int(a)`` per call and the sign juggling that follows cost more
    than the division the helper exists for.
    """
    if type(a) is int and type(b) is int:
        if b == 0:
            raise ZeroDivisionError("integer division by zero, which C++ leaves undefined")
        quotient = a // b
        if quotient < 0 and quotient * b != a:
            quotient += 1
        return quotient
    a, b = int(a), int(b)
    if b == 0:
        raise ZeroDivisionError("integer division by zero, which C++ leaves undefined")
    quotient = abs(a) // abs(b)
    return int(quotient if (a < 0) == (b < 0) else -quotient)


def imod(a: Any, b: Any) -> int:
    """``a % b`` for two integers, with the sign of ``a`` as C gives it.

    Python's remainder carries the sign of the divisor, so where the two signs disagree the
    C remainder is the divisor away; two ``int``s are answered without asking what they are.
    """
    if type(a) is int and type(b) is int:
        if b == 0:
            raise ZeroDivisionError("integer division by zero, which C++ leaves undefined")
        remainder = a % b
        return remainder if remainder == 0 or (remainder < 0) == (a < 0) else remainder - b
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
    """``a % b`` when the types were not known: numbers as C's remainder, collections as theirs."""
    if _integer(a) and _integer(b):
        return imod(a, b)
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        return math.fmod(a, b)
    return a % b


def to_int(value: Any) -> int:
    """A value stored into an integer: truncated toward zero, as C converts."""
    kind = type(value)
    if kind is int:
        return value
    if kind in _WHOLE_TYPES:
        # What a translated loop stores, nearly every time: a decoded buffer's element, whose
        # own type has already said it is a whole number, so no float() to ask about it.
        return int(value)
    if isinstance(value, str):
        return ord(value[:1] or "\0")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if hasattr(value, "__index__"):  # a class's ``operator int()``
        return int(value)
    number = float(value)
    if not math.isfinite(number):
        raise OverflowError(f"{number} does not fit in an integer, which C++ leaves undefined")
    return int(number)


#: ``struct``'s single-precision member, which rounds a ``double`` to the nearest ``float``
#: in the C library's own rounding: asking NumPy for the same rounding costs nearly three
#: times as much, and a fill loop asks on every entry.
_FLOAT = struct.Struct("f")


def f32(value: Any) -> Any:
    """A value stored into a ``float``: rounded to single precision, handed back as a float -
    or an array of values, each rounded, as a fill loop written as arrays stores them.

    A NumPy decimal is one of these as much as Python's own is - the branch of a float read
    loop hands one over at every entry - and rounding one with ``struct`` is 100 ns against
    the 511 that asking NumPy for a scalar's array costs.
    """
    kind = type(value)
    if kind is float or kind is np.float64:
        try:
            return _FLOAT.unpack(_FLOAT.pack(value))[0]
        except OverflowError:
            # Beyond a float's range, where C's conversion makes an infinity.
            return float(np.float32(value))
    if kind in _DECIMAL_TYPES:
        return _FLOAT.unpack(_FLOAT.pack(value))[0]
    if isinstance(value, np.floating):
        return _FLOAT.unpack(_FLOAT.pack(value))[0]
    if np.ndim(value):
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
    kind = type(value)
    if kind is int:
        number = value
    elif kind in _WHOLE_TYPES:
        number = int(value)
    else:
        number = to_int(value)
        if type(number) is not int:
            number = int(number)
    low = -(1 << (bits - 1)) if signed else 0
    if low <= number < (1 << bits) + low:
        return number
    number &= (1 << bits) - 1
    if signed and number >> (bits - 1):
        return number - (1 << bits)
    return number


def _from_decimal(value: Any, low: int, high: int, bits: int, signed: bool) -> int:
    """A ``float`` converted as C converts it: truncated toward zero, then narrowed to the
    type's width.

    A value C leaves undefined - an infinity, a NaN - goes to :func:`wrap`, which says so in
    a sentence rather than Python's own. It is one conversion in a read loop of a float
    branch that this saves: 311 ns a turn for :func:`wrap`'s questions about what kind of
    number it was given, against 70 for the truncation the type has already asked for.
    """
    try:
        number = int(value)
    except (OverflowError, ValueError):
        return wrap(value, bits, signed)
    return number if low <= number < high else wrap(number, bits, signed)


# The typed conversions below each ask their own bounds as literals and answer the number
# they were handed where it is in range, which is what a translated loop does on nearly
# every entry; anything else goes to `_elsewhere`, which knows every question a rarer kind
# of value raises. The bounds are baked in rather than looked up, since the lookup alone was
# a third of the call.
#
# Which kind a value is, is asked of its own type and not of NumPy's abstract classes: an
# `isinstance` against `np.integer` is 34 ns and against `(float, np.floating)` 95, where a
# set of the scalar types holds a type object's hash - the types are interned, so the hash is
# already the address - in 8 ns. A decoded buffer's element - what a bulk read hands a
# translated loop at every entry, and what a NumPy array's element is - is one of a dozen
# types in all, and they are named here by the type itself.
#
# Three kinds of number reach them. A plain `int` is the first, and answers without a call.
# A NumPy scalar of a whole number is asked for `int()` and then for its bounds, which is
# what the type has already said. A NumPy `float` is not one of these at all - C converts it
# by truncation - and a type that says of itself that it is a whole number (`__index__`) is
# one without NumPy's help.
#
# The questions are asked in the order a read loop meets them: an integer branch's scalar, a
# float branch's, and everything else - a `bool`, a class's own conversion, a string - last,
# where an exception costs nothing that a loop pays at every entry.

#: The NumPy scalar types that are a whole number, `bool` included, since `int()` of one is
#: the number and the bounds are then the typed conversion's own question.
_WHOLE_TYPES = frozenset({
    bool, np.bool_, np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
})

#: The NumPy scalar types that are a decimal, which C truncates toward zero. `longdouble` is
#: not one of them: it is 80 or 128 bits wide, which no branch of a ROOT file is.
_DECIMAL_TYPES = frozenset({np.float16, np.float32, np.float64})


def _elsewhere(value: Any, low: int, high: int, bits: int, signed: bool) -> int:
    """A value of a kind a read loop does not meet: a decimal, a class's ``operator int()``,
    a string's first character, an array - or one that does not fit, which wraps."""
    if isinstance(value, (float, np.floating)):
        return _from_decimal(value, low, high, bits, signed)
    try:
        index = value.__index__()
    except AttributeError:
        return wrap(value, bits, signed)
    if low <= index < high:
        return index
    return wrap(index, bits, signed)


def u8(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if 0 <= value < 256:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if 0 <= number < 256:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, 0, 256, 8, False)
    else:
        return _elsewhere(value, 0, 256, 8, False)
    return wrap(value, 8, False)


def u16(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if 0 <= value < 65536:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if 0 <= number < 65536:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, 0, 65536, 16, False)
    else:
        return _elsewhere(value, 0, 65536, 16, False)
    return wrap(value, 16, False)


def u32(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if 0 <= value < 4294967296:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if 0 <= number < 4294967296:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, 0, 4294967296, 32, False)
    else:
        return _elsewhere(value, 0, 4294967296, 32, False)
    return wrap(value, 32, False)


def u64(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if 0 <= value < 18446744073709551616:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if 0 <= number < 18446744073709551616:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, 0, 18446744073709551616, 64, False)
    else:
        return _elsewhere(value, 0, 18446744073709551616, 64, False)
    return wrap(value, 64, False)


def i8(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if -128 <= value < 128:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if -128 <= number < 128:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, -128, 128, 8, True)
    else:
        return _elsewhere(value, -128, 128, 8, True)
    return wrap(value, 8, True)


def i16(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if -32768 <= value < 32768:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if -32768 <= number < 32768:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, -32768, 32768, 16, True)
    else:
        return _elsewhere(value, -32768, 32768, 16, True)
    return wrap(value, 16, True)


def i32(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if -2147483648 <= value < 2147483648:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if -2147483648 <= number < 2147483648:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, -2147483648, 2147483648, 32, True)
    else:
        return _elsewhere(value, -2147483648, 2147483648, 32, True)
    return wrap(value, 32, True)


def i64(value: Any) -> int:
    kind = type(value)
    if kind is int:
        if -9223372036854775808 <= value < 9223372036854775808:
            return value
    elif kind in _WHOLE_TYPES:
        number = int(value)
        if -9223372036854775808 <= number < 9223372036854775808:
            return number
    elif kind is float or kind in _DECIMAL_TYPES:
        return _from_decimal(value, -9223372036854775808, 9223372036854775808, 64, True)
    else:
        return _elsewhere(value, -9223372036854775808, 9223372036854775808, 64, True)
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
