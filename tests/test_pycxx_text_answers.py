"""What a library's method answers as a C string is indexed as one: its character is a number.

``obj->GetTitle()[0]`` is a ``char`` in C++, nought where the text has ended, though the
translation knows nothing of ``obj``'s class. It is told the methods that answer text by name.
``<cctype>`` asks what kind of character a number is. What is expected here is what the program
prints compiled, with a class of those methods.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from pycxx import run_source, runtime, translate
from pycxx.dialect import active, using

PROGRAM = r"""
#include <cctype>
#include <iostream>
#include <string>
template <class T> void asked(T &held) {
   if (!held.label()[4]) std::cout << "ended ";
   if (held.label()[0] == 'n') std::cout << "n first ";
   char c = held.label()[1];
   std::cout << c << held.label()[2] << " ";
   for (int i = 0; held.label()[i]; ++i) std::cout << isupper(held.label()[i]);
   std::cout << " " << held.items()[1] << std::endl;
}
"""


class Held:
    def label(self) -> str:
        return "naMe"

    def items(self) -> list[int]:
        return [4, 5]


def test_a_method_known_to_answer_text_is_indexed_for_its_characters(capsys) -> None:
    with using(replace(active(), text_methods=frozenset({"label"}))):
        run_source(PROGRAM, "asked.cxx", (Held(),))
    assert capsys.readouterr().out == "ended n first aM 0010 5\n"


def test_the_text_of_a_string_ends_with_a_nought(capsys) -> None:
    run_source(
        r"""
#include <cstdio>
#include <string>
void ended() {
   std::string s;
   if (!s.c_str()[0]) puts("empty");
   s = "ab";
   printf("%d\n", s.c_str()[1]);
}
""",
        "ended.cxx",
    )
    assert capsys.readouterr().out == "empty\n98\n"


@pytest.mark.parametrize(
    ("name", "kinds"),
    [
        ("isalnum", "aZ7"), ("isalpha", "aZ"), ("isdigit", "7"), ("isxdigit", "a7"),
        ("islower", "a"), ("isupper", "Z"), ("isspace", " \n"), ("isblank", " "),
        ("ispunct", "!"), ("isgraph", "aZ7!"), ("isprint", "aZ7 !"), ("iscntrl", "\n\x7f"),
    ],
)  # fmt: skip
def test_each_question_of_cctype_is_answered_for_every_kind_of_character(name, kinds) -> None:
    asked = getattr(runtime, name)
    assert "".join(c for c in "aZ7 !\n\x7f" if asked(ord(c))) == kinds
    assert asked(200) == 0 and asked(-1) == 0
    assert f"{name}(" in translate(f"int f(char c) {{ return std::{name}(c); }}")
