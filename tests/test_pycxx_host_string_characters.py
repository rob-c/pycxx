"""A ``char`` made into one of a host's strings: the text C++ fills it with, not its number."""

from __future__ import annotations

import dataclasses

import pytest

from pycxx import translate
from pycxx.dialect import active, using


@pytest.mark.parametrize(
    ("statement", "made"),
    [
        ("Text s('a');", "s = CXX.Text(chr(ord('a')))"),
        ("Text s(c, 2 + n);", "s = CXX.Text(chr(c) * (2 + n))"),
        ("Text s = c;", "s = CXX.Text(chr(c))"),
        ("Text s; s = c;", "s = CXX.Text(chr(c))"),
        ("f(Text(c));", "f(CXX.Text(chr(c)))"),
        ("Text s(n);", "s = CXX.Text(n)"),
        ("Text s(\"ab\", c, n);", "s = CXX.Text('ab', c, n)"),
    ],
)  # fmt: skip
def test_a_string_class_takes_a_character_as_text(statement: str, made: str) -> None:
    strings = dataclasses.replace(active(), string_classes=frozenset({"Text"}))
    with using(strings):
        told = translate(f"void m(char c, int n) {{ {statement} }}", "m.C")
    assert made in told
