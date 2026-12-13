"""A sine beside the cosine of the same angle is the combined call's, as a compiler makes it.

Which sines are joined was measured with cling 6.40.04 on an arm64 Mac, by counting the
angles of 100,000 whose sine differs from ``sin``'s own: 450 of them in each joined case."""

from __future__ import annotations

import ctypes
import math
import types

import pytest

from pycxx import translate
from pycxx.runtime.sincos import paired_sin
from pycxx.std.sincos import paired_sine, sincos


def written(body, signature="double f(double x, double y, int i)"):
    """The Python of a function of ``body``."""
    return translate("#include <cmath>\n" + signature + " { " + body + " }")


JOINED = [
    "double c = cos(x); return c + sin(x);",
    "double s = std::sin(x), c = cos(x); return s + c;",
    "return sin(i * x + 1.0) / cos(i * x + 1.0);",
    "double c = cos(-x); g(); double s = sin(-x); return c + s;",
    "x = y; double s = sin(x); double c = cos(x); return s + c;",
    "double s = sin(x); if (cos(x) > 0) return s; return 0;",
    "double s = sin(x); switch (int(cos(x))) { case 1: return s; } return 0;",
    "double s = sin(x); for (double c = cos(x); c < 1; c++) s++; return s;",
    "for (;;) return sin(x) * cos(x);",
    "double c = cos(x), r = sqrt(x), s = sin(x); return c + s + r;",
]
APART = [
    "return sin(x);",
    "return sin(x) + cos(y);",
    "double s = sin(x); x = y; return s + cos(x);",
    "double s = sin(x); x++; return s + cos(x);",
    "double s = sin(x); h(x); return s + cos(x);",
    "double s = sin(x); if (i) { return cos(x); } return s;",
    "double s = sin(x); while (i--) s += cos(x); return s;",
    "return i ? sin(x) : cos(x);",
    "return cos(x) > 0 && sin(x) > 0;",
    "auto l = [](double x) { return cos(x); }; return sin(x);",
    "double a[2] = {x, y}; return sin(a[0]) + cos(a[0]);",
    "return sin(x + fabs(y)) + cos(x + fabs(y));",
    "return sin(x * 2.0) + cos(x * 2);",
]


@pytest.mark.parametrize("body", JOINED)
def test_a_sine_is_joined_with_a_cosine_of_its_angle_in_its_basic_block(body):
    made = written(body)
    assert "paired_sin(" in made
    assert "paired_sin(x) + cos(y)" not in made


@pytest.mark.parametrize("body", APART)
def test_a_sine_with_no_cosine_of_its_angle_in_its_basic_block_is_its_own(body):
    assert "paired_sin(" not in written(body)


def test_a_sine_of_a_float_or_of_the_programs_own_function_is_not_the_doubles():
    assert "paired_sin(" not in written("return sin(x) + cos(x);", signature="double f(float x)")
    own = "double sin(double x) { return 2 * x; }\ndouble f(double x) { return sin(x) + cos(x); }"
    assert "paired_sin(" not in translate(own)


def test_the_combined_sine_is_the_systems_where_it_has_one():
    """On a Mac, 0.4% of the angles from -3.2 to 3.2 have a sine ``sin`` does not give."""
    angles = [-3.2 + i * 6.4e-5 for i in range(100000)]
    sines, cosines = zip(*map(sincos, angles), strict=True)
    assert cosines == tuple(map(math.cos, angles))
    apart = sum(s != math.sin(x) for s, x in zip(sines, angles, strict=True))
    combined = hasattr(ctypes.CDLL(None), "__sincos_stret")
    assert 0 < apart < 1000 if combined else apart == 0
    assert sines == pytest.approx([math.sin(x) for x in angles], rel=3e-16)


def test_a_library_without_the_combined_function_gives_sin_itself():
    assert paired_sine(types.SimpleNamespace()) is math.sin


def test_the_joined_sine_of_what_is_no_finite_number_is_sins():
    assert paired_sin(0.5) == sincos(0.5)[0]
    assert math.isnan(paired_sin(math.nan))
