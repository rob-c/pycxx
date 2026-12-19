"""The stdlib wave: the <complex> functions, the regex surface, and the tagged unions.

Each test here exercises a definition the way the translated program reaches
it - ``std::norm(c)`` arrives as ``ROOT.std.norm(c)``, which is this module's
``norm``, and ``std::optional<int> o = 7`` arrives as a construction of
``optional['int']`` - because the definitions live in :mod:`pycxx.std.stdlib`
while the ``std`` host that names them is wired in :mod:`pycxx.std.containers`,
a file this wave does not own.
"""

from __future__ import annotations

import math

import pytest

from pycxx.std import stdlib


def test_norm_of_a_complex_gives_its_squared_magnitude():
    #: ``std::norm`` squared-magnitudes a complex; the report's row prints 25 of (3, 4).
    made = stdlib.complex_type("double")(3.0, 4.0)
    assert stdlib.norm(made) == 25.0


def test_norm_of_a_real_number_gives_its_square():
    #: The C++ overload of a real takes it as a complex with no imaginary part.
    assert stdlib.norm(3.0) == 9.0


def test_conj_turns_the_sign_of_the_imaginary_part():
    #: The report's row prints "3 -4" of a conjugated (3, 4).
    made = stdlib.complex_type("double")(3.0, 4.0)
    flipped = stdlib.conj(made)
    assert (flipped.real(), flipped.imag()) == (3.0, -4.0)


def test_conj_of_a_real_number_answers_the_complex_of_it():
    made = stdlib.conj(3.0)
    assert (made.real(), made.imag()) == (3.0, 0.0)


def test_polar_of_no_angle_gives_the_real_magnitude():
    #: ``std::polar(2.0, 0.0)`` is 2 on the real axis, the report's row prints "2 0".
    made = stdlib.polar(2.0, 0.0)
    assert (made.real(), made.imag()) == (2.0, 0.0)


def test_polar_of_a_unit_angle_gives_the_point_on_the_circle():
    #: ``std::polar(1.0, 1.0)`` is (cos 1, sin 1), the row prints "0.540302 0.841471".
    made = stdlib.polar(1.0, 1.0)
    assert made.real() == pytest.approx(math.cos(1.0))
    assert made.imag() == pytest.approx(math.sin(1.0))


def test_polar_of_a_single_argument_takes_the_angle_as_zero():
    made = stdlib.polar(2.0)
    assert (made.real(), made.imag()) == (2.0, 0.0)


def test_polar_keeps_single_precision_when_the_magnitude_is_single():
    #: A ``std::polar(2.0f, 1.0f)`` is a ``complex<float>``, whose parts stay narrow.
    import numpy as np

    made = stdlib.polar(np.float32(2.0), np.float32(1.0))
    assert type(made) is stdlib.complex_type("float")
