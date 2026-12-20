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
