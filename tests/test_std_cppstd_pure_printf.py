"""C stdio formatting keeps widths, argument counts and explicit output destinations."""

from __future__ import annotations

import io

import pytest

from pycxx.std import printf, streams


@pytest.mark.parametrize(
    ("fmt", "arguments", "expected"),
    [
        ("%hhd %hhu %lld %zu", (255, -1, 2**40, -1), "-1 255 1099511627776 18446744073709551615"),
        ("%s %c %p", (None, 65, None), "(null) A (nil)"),
        ("%*.*f", (-7, 2, 1.25), "1.25   "),
        ("%a %A", (1.25, 1.25), "0x1.4p+0 0X1.4P+0"),
        ("%#x %% %03d", (42, 7), "0x2a % 007"),
    ],
)
def test_c_formatting_preserves_integer_widths_flags_and_argument_order(fmt, arguments, expected):
    assert printf.cformat(fmt, *arguments) == expected
    assert printf.sprintf(fmt, *arguments) == expected


def test_formatted_writes_report_counts_and_use_the_requested_channel(capsys) -> None:
    target = io.StringIO()
    assert printf.fprintf(target, "%04d", 7) == 4
    assert target.getvalue() == "0007"
    assert printf.printf("x=%d", 2) == 3
    assert printf.puts(" line") == 1 and printf.putchar(65) == 1
    assert printf.fprintf("stderr", "%s", "error") == 5
    captured = capsys.readouterr()
    assert captured.out == "x=2 line\nA" and captured.err == "error"


def test_missing_format_arguments_and_count_pointer_writes_raise_specific_errors() -> None:
    with pytest.raises(TypeError, match="wants more than the 0 arguments"):
        printf.cformat("%d")
    with pytest.raises(ValueError, match="%n writes a count through a pointer"):
        printf.cformat("%n", 0)


#: What clang's C prints on this conversion, ROOT 6.40.04 asked: the fewest digits that say the
#: number, or as many as are asked for, a subnormal written from its first bit as any other.
HEXADECIMAL = [
    ("%a", 1.0, "0x1p+0"), ("%a", 0.1, "0x1.999999999999ap-4"), ("%a", 0.0, "0x0p+0"),
    ("%a", -0.0, "-0x0p+0"), ("%.3a", 0.1, "0x1.99ap-4"), ("%A", 255.75, "0X1.FF8P+7"),
    ("%20a", 1.5, "            0x1.8p+0"), ("%-20a|", 1.5, "0x1.8p+0            |"),
    ("%+a", 2.0, "+0x1p+1"), ("%#a", 1.0, "0x1.p+0"), ("%020a", -1.5, "-0x000000000001.8p+0"),
    ("%a", float("inf"), "inf"), ("%06a", -float("inf"), "  -inf"), ("%a", float("nan"), "nan"),
    ("%.20a", 0.5, "0x1.00000000000000000000p-1"), ("%a", 5e-324, "0x1p-1074"),
    ("%a", 1e-310, "0x1.2688b70e62bp-1030"), ("%.2a", 1.999, "0x1.00p+1"), ("% a", 1.0, " 0x1p+0"),
    ("%.2a", 0.0, "0x0.00p+0"),
]  # fmt: skip


@pytest.mark.parametrize(("fmt", "value", "expected"), HEXADECIMAL)
def test_a_number_in_hexadecimal_is_written_as_c_writes_it(fmt, value, expected):
    assert printf.cformat(fmt, value) == expected


def test_a_stream_writes_hexadecimal_to_the_last_bit_whatever_its_precision(capsys):
    streams.cout << streams.hexfloat << streams.setprecision(2) << 1.5 << " " << 0.1
    streams.cout << " " << streams.showpos << 2.0 << streams.noshowpos << streams.defaultfloat
    streams.cout << streams.setprecision(6) << streams.endl
    assert capsys.readouterr().out == "0x1.8p+0 0x1.999999999999ap-4 +0x1p+1\n"


def test_a_conversion_naming_its_argument_by_position_takes_that_one() -> None:
    """POSIX's ``n$`` is what a macro writes when its format names the arguments out of order;
    every conversion then counts from one, whatever the conversions before it took."""
    assert printf.cformat("%3$i-%1$f", 0.5, 0, 5) == "5-0.500000"
    assert printf.cformat("%1$s %2$s %1$s", "a", "b") == "a b a"


def test_a_position_past_the_last_argument_is_refused() -> None:
    """C reads past its arguments where a format names one too high; a kit that ran arbitrary
    C++ says so instead of formatting whatever was beside them."""
    with pytest.raises(TypeError, match="wants argument 4, and it was given 2"):
        printf.cformat("%4$d", 1, 2)
