"""A conversion to an integer type keeps what fits and wraps what does not.

The translated loop stores into an integer's width on every iteration - a fill loop's
counter, a comparison's promotion - and a number already in the type's range is that
number: masking it and sign-extending it again costs more than the arithmetic it guards.
So `wrap` asks first, and answers the number itself when it is in range.
"""

from __future__ import annotations

import pytest

from pycxx import run_source


def test_a_conversion_to_an_integer_wraps_exactly_where_the_type_ends(
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = r"""
    #include <cstdint>
    #include <cstdio>

    int prog()
    {
       std::int8_t a = 127; a++;
       std::uint8_t b = 0; b--;
       std::int16_t c = 32767; c++;
       std::uint16_t d = 65535; d++;
       std::int32_t e = 2147483647; e++;
       std::uint32_t f = 4294967295u; f++;
       std::int64_t g = 9223372036854775807LL; g++;
       std::uint64_t h = 18446744073709551615ULL; h++;
       std::int16_t from_double = (std::int16_t)-2.75;
       std::uint8_t from_char = (std::uint8_t)'A';
       printf("%d %u %d %u %lld %llu %d %u\n", (int)a, (unsigned)b, (int)c, (unsigned)d,
              (long long)g, (unsigned long long)h, (int)from_double, (unsigned)from_char);
       return 0;
    }
    """
    run_source(source, "prog.C")
    assert capsys.readouterr().out == (
        "-128 255 -32768 0 9223372036854775808 0 -2 65\n"
    )


def test_a_number_the_type_holds_is_answered_as_the_number_it_is() -> None:
    """The fast path is the point: an in-range integer is not masked, so the very object
    the loop holds is what comes back - no wide-int masking, no ``to_int``."""
    from pycxx.std.arith import u64

    held = 10**15
    assert u64(held) is held


def test_a_c_remainder_keeps_the_sign_of_its_dividend_wherever_pythons_differs() -> None:
    """C's ``%`` takes its quotient from ``trunc(a/b)``, Python's from ``floor(a/b)``: the two
    agree except where they rounded differently, and the in-range path answers a pair of
    integers without asking what they are, so the corners - a negative divisor, a dividend
    of the other sign, an exact multiple - are what say the answer is still C's."""
    from pycxx.std.arith import idiv, imod

    values = [-10**7, -7, -3, -1, 0, 1, 2, 3, 7, 10**7, 2**63, -(2**63), 2**70]
    for a in values:
        for b in values:
            if b == 0:
                continue
            magnitude = abs(a) // abs(b)
            quotient = magnitude if (a < 0) == (b < 0) else -magnitude
            assert idiv(a, b) == quotient, (a, b)
            assert imod(a, b) == a - b * quotient, (a, b)
            assert abs(imod(a, b)) < abs(b), (a, b)
    with pytest.raises(ZeroDivisionError, match="integer division by zero"):
        idiv(1, 0)
    with pytest.raises(ZeroDivisionError, match="integer division by zero"):
        imod(1, 0)


def test_a_single_precision_round_is_the_nearest_float_even_past_the_types_end() -> None:
    """A ``float`` store rounds to the nearest 24-bit mantissa and, beyond the type's range,
    is an infinity as C's conversion makes it - the case the fast path hands back to NumPy
    rather than asking ``struct`` to pack a number no ``float`` holds."""
    import struct

    import numpy as np

    from pycxx.std.arith import f32

    for value in (
        0.0, -0.0, 0.1, 1.0, 2.0**-149, 1e-46, 16777217.0, 3.4028235e38, 3.4028236e38,
        -3.4028236e38, 1e308, float("inf"), float("-inf"),
    ):
        try:
            wanted = repr(struct.unpack("f", struct.pack("f", value))[0])
        except OverflowError:
            # Python 3.13's struct refuses to pack what no float holds, where the
            # versions before it packed it as the infinity C's conversion makes
            wanted = repr(float("inf") if value > 0 else float("-inf"))
        assert repr(f32(value)) == wanted, value
    assert f32(1e308) == float("inf")
    assert f32(-1e308) == float("-inf")
    assert repr(f32(-0.0)) == "-0.0"
    assert f32(float("nan")) != f32(float("nan"))
    # A whole array of them is still rounded element by element, as a fill loop stores it.
    assert list(f32(np.array([0.1, 1.5]))) == [float(np.float32(0.1)), 1.5]


def test_a_string_class_fits_a_string_parameter_of_an_overload_set() -> None:
    """A string class of the active dialect's converts to the string a parameter takes, as
    C++ does by the class's own operator: a call with one in hand goes to the overload for
    the string and not to a refusal between it and the others."""
    from dataclasses import replace

    from pycxx.dialect import active, using
    from pycxx.std.objects import Overloaded

    def takes_text(name, value):
        return f"text {value}"

    def takes_int(name, value):
        return f"int {value}"

    both = Overloaded(
        "SetParameter",
        (takes_text, 2, 2, (str, str), ("const char *", "const char *")),
        (takes_int, 2, 2, (str, int), ("const char *", "int")),
    )
    with using(replace(active(), string_classes=frozenset({"TString"}))):
        made = type("TString", (), {"__str__": lambda self: "a value"})()
        assert both("n", made) == "text a value"


def test_mod_leaves_a_collection_to_its_own_remainder() -> None:
    import numpy as np

    from pycxx.std.arith import mod

    class Vectorish:
        def __init__(self, values: list[int]) -> None:
            self.values = values

        def __mod__(self, other: int) -> list[int]:
            return [value % other for value in self.values]

    assert mod(Vectorish([1, 2, 3]), 2) == [1, 0, 1]
    assert list(mod(np.array([4, 5, 6]), 2)) == [0, 1, 0]
    assert mod(5.5, 2.0) == 1.5
