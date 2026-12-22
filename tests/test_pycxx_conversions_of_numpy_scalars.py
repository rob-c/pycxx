"""A decoded buffer's element converts as the C type it was read as.

A bulk read hands a translated loop one NumPy scalar an entry - ``np.int16``, ``np.float32``,
``np.bool_`` - and the conversion of it is paid at every entry of a ten-million-entry loop.
Which kind of number it is, is therefore asked of the value's own type, in a set of the
scalar types, and not of NumPy's abstract classes: an ``isinstance`` against ``np.integer``
costs a third of the conversion it guards. The answers must be the ones the questions gave,
for every scalar type a branch of a ROOT file can be - and for the ones outside the set, a
``longdouble``, a Python ``bool``, a string, a class's own ``operator int()`` - which take
the slow way round.
"""

from __future__ import annotations

import numpy as np
import pytest

from pycxx.std import arith

#: Every NumPy scalar type a branch of a ROOT file is read as, with a value of it.
SCALARS = {
    "int8": np.int8(-3),
    "int16": np.int16(-300),
    "int32": np.int32(-70000),
    "int64": np.int64(-5000000000),
    "uint8": np.uint8(200),
    "uint16": np.uint16(60000),
    "uint32": np.uint32(4000000000),
    "uint64": np.uint64(2**63 + 5),
    "bool_": np.bool_(True),
    "float16": np.float16(3.5),
    "float32": np.float32(-3.7),
    "float64": np.float64(-3.7),
}

#: Each integer type of C with the conversions that reach it: ``(low, high, bits, signed)``.
WHOLE = (
    (arith.u8, 0, 256, 8, False),
    (arith.u16, 0, 65536, 16, False),
    (arith.u32, 0, 2**32, 32, False),
    (arith.u64, 0, 2**64, 64, False),
    (arith.i8, -128, 128, 8, True),
    (arith.i16, -32768, 32768, 16, True),
    (arith.i32, -(2**31), 2**31, 32, True),
    (arith.i64, -(2**63), 2**63, 64, True),
)


def reference(value: object, low: int, high: int, bits: int, signed: bool) -> int:
    """What C's conversion of ``value`` to an integer that wide is: truncated toward zero,
    then narrowed to the type's width, which is the number the conversion is defined as."""
    number = int(value) if not isinstance(value, (float, np.floating)) else int(float(value))
    if low <= number < high:
        return number
    number &= (1 << bits) - 1
    if signed and number >> (bits - 1):
        return number - (1 << bits)
    return number


@pytest.mark.parametrize(("name", "value"), sorted(SCALARS.items()))
@pytest.mark.parametrize(("convert", "low", "high", "bits", "signed"), WHOLE)
def test_a_numpy_scalar_converts_as_the_c_type_it_was_read_as(
    name: str, value: np.generic, convert, low: int, high: int, bits: int, signed: bool
) -> None:
    """Every scalar type, into every integer type, is the number C makes of it."""
    assert convert(value) == reference(value, low, high, bits, signed)


def test_a_numpy_decimal_truncates_toward_zero_as_c_does() -> None:
    """``(int)-3.7`` is ``-3``, and ``(unsigned long long)-3.7`` wraps it, as C's does."""
    assert arith.i64(np.float32(-3.7)) == -3
    assert arith.i8(np.float64(130.9)) == -126  # 130 narrowed to a signed char
    assert arith.u64(np.float32(-3.7)) == 2**64 - 3


def test_a_number_of_a_wider_kind_than_the_set_holds_takes_the_slow_way() -> None:
    """``longdouble`` is 80 or 128 bits wide, which no branch of a file is, and is not one of
    the types the conversion names - it must still convert, and as C does."""
    value = np.longdouble(3.9)
    assert arith.u64(value) == 3
    assert arith.i16(np.longdouble(-3.9)) == -3


def test_a_python_number_and_a_bool_convert_as_they_did() -> None:
    """The kinds a program computes with rather than reads: an ``int`` answers itself, a
    ``bool`` is its number, a decimal truncates and a string is its first character."""
    assert arith.u64(7) == 7
    assert arith.i8(-129) == 127
    assert arith.u8(True) == 1
    assert arith.u8("A") == 65
    assert arith.f32(2.0) == 2.0
    assert arith.f32(np.float32(2.5)) == 2.5


def test_a_class_with_its_own_operator_int_is_asked_for_it() -> None:
    """A type that says of itself that it is a whole number converts by that answer."""

    class Whole:
        def __index__(self) -> int:
            return 42

    class Decimal:
        def __float__(self) -> float:
            return 42.9

    assert arith.u64(Whole()) == 42
    assert arith.i64(Decimal()) == 42


def test_an_infinity_or_a_nan_is_refused_in_a_sentence() -> None:
    """C leaves the conversion of one undefined, so it is refused rather than guessed."""
    with pytest.raises(OverflowError, match="does not fit in an integer"):
        arith.u64(float("inf"))
    with pytest.raises(OverflowError, match="does not fit in an integer"):
        arith.i32(float("nan"))


def test_to_int_is_the_number_of_what_it_is_given() -> None:
    """``to_int`` is the conversion with no width asked of it: a whole number as it is."""
    assert arith.to_int(7) == 7
    assert arith.to_int(np.int16(-3)) == -3
    assert arith.to_int(np.bool_(False)) == 0
    assert arith.to_int(-3.9) == -3
    assert arith.to_int("B") == 66


def test_wrapping_reduces_a_numpy_scalar_to_the_width_it_is_stored_in() -> None:
    """``wrap`` is handed a decoded buffer's element as often as a plain ``int``."""
    assert arith.wrap(np.int16(-3), 8, True) == -3
    assert arith.wrap(np.uint64(300), 8, False) == 44
    assert arith.wrap(np.float32(-3.7), 16, True) == -3
    assert arith.wrap(True, 8, False) == 1
