"""A loop over a braced list: its elements are of the one type the list is of.

``for (auto &&x : {a, b, c})`` walks ``std::initializer_list<T>``, so C++ deduces ``T`` from
the items and ``x`` is a ``T`` - which is what makes ``x``'s members and its arithmetic the
types they are. Without it the loop variable is of no type at all, and an expression over it
is translated as Python's would be: ``std::string + x.member`` reaches ``str + int``.

The two lists here are of a type the translation knows - ``float`` - so what is written for
a product of one is what C++ writes: a ``float`` product, rounded to a ``float``.
"""

from __future__ import annotations

from pycxx import translate


def test_a_loop_over_a_braced_list_of_one_type_walks_that_type() -> None:
    after = translate(
        "void f() { float out = 0; for (auto &&x : {1.0f, 2.0f}) out = x * 3; }", "f.cxx"
    )
    assert "f32(x * 3)" in after


def test_a_loop_over_a_braced_list_of_two_types_walks_none_of_them() -> None:
    """``{1, 2.0}`` is no ``initializer_list`` at all - C++ refuses it - so there is no one
    type to declare the loop variable with, and the product is left as written."""
    after = translate(
        "void f() { double out = 0; for (auto &&x : {1, 2.0}) out = x * 3; }", "f.cxx"
    )
    assert "f32(x * 3)" not in after and "x * 3" in after
