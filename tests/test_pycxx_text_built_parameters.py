"""A parameter of a class a C string builds takes the string as that class's text.

C++ converts the character array with the class's own constructor wherever one is wanted, and
nothing here infers a class from a ``str``: without the dialect's list of such classes the text
itself reaches the callee, where the class's own operators - ``c1 || c2`` of two cuts - are
what the program asked for.
"""

from __future__ import annotations

import dataclasses

import pytest

from pycxx import translate
from pycxx.dialect import active, using


@pytest.mark.parametrize(
    ("source", "made"),
    [
        ('void f(Cut c) {}\nvoid g() { f("x > 1"); }', "f(CXX.Cut('x > 1'))"),
        ('void f(Cut c) {}\nvoid g(const char *t) { f(t); }', "f(CXX.Cut(t))"),
        ('void f(Cut c) {}\nvoid g(Cut c) { f(c); }', "f(c)"),
        ('void f(Cut &c) {}\nvoid g() { f("x > 1"); }', "f(CXX.Cut('x > 1'))"),
    ],
)  # fmt: skip
def test_a_parameter_of_a_text_built_class_takes_a_string_as_its_text(
    source: str, made: str
) -> None:
    built = dataclasses.replace(active(), text_built=frozenset({"Cut"}))
    with using(built):
        told = translate(source, "cut.C")
    assert made in told


def test_a_dialect_that_names_no_text_built_class_passes_the_string_as_it_is() -> None:
    told = translate('void f(Cut c) {}\nvoid g() { f("x > 1"); }', "cut.C")
    assert "f('x > 1')" in told


def test_a_built_constructor_of_the_programs_own_is_given_the_text_too() -> None:
    source = (
        "struct Kept { Kept(Cut c) {} };\n"
        'void g() { Kept kept("x > 1"); }\n'
    )
    built = dataclasses.replace(active(), text_built=frozenset({"Cut"}))
    with using(built):
        told = translate(source, "cut.C")
    assert "Kept(CXX.Cut('x > 1'))" in told
