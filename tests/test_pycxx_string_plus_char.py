"""``s + '/'``: a character joined to a string is the character, not its number.

A ``char`` is a number in a translated program, as it is in C++, and a ``std::string``'s
``operator+`` takes one as the character it names. Where the translation knows a side is a
string object it writes the character's text; where it cannot tell - the element of a
``std::vector<std::string>``, what a library's call gave - the runtime joins it if that side
turns out to be text. What the program prints here is what it prints compiled.
"""

from __future__ import annotations

import numpy as np

from pycxx import run_source, translate
from pycxx.runtime import char_joined
from pycxx.std.containers import string

#: Paths built as a test of a file's samples builds them: a file, a slash and a tree.
PROGRAM = r"""
#include <cstdio>
#include <string>
#include <vector>
struct Named { std::string name; char mark; };
std::string path(const std::string &file, const std::string &tree) { return file + '/' + tree; }
void joined() {
   std::vector<std::string> names{"a.root", "b.root"};
   std::string dataset = "t";
   char c = '/';
   std::string one = names[0] + '/' + dataset;
   std::string two = dataset + c;
   std::string three = '#' + dataset;
   std::string four = c + names[1] + ':' + dataset;
   Named named{"n", '!'};
   std::string five = named.name + named.mark + (dataset + '?');
   const char *text = "abcdef";
   const char *moved = text + 2;
   int code = 'a' + 1;
   std::vector<std::string> all;
   for (auto i = 0; i < 4; i++) all.push_back(names[i / 2] + '/' + dataset);
   printf("%s %s %s %s %s %s %d\n", one.c_str(), two.c_str(), three.c_str(), four.c_str(),
          five.c_str(), moved, code);
   printf("%s %s %s\n", all[1].c_str(), all[2].c_str(), path("f.root", "tree").c_str());
}
"""


def test_a_character_joined_to_a_string_is_the_character(capsys) -> None:
    run_source(PROGRAM, "joined.cxx")
    assert capsys.readouterr().out == (
        "a.root/t t/ #t /b.root:t n!t? cdef 98\na.root/t b.root/t f.root/tree\n"
    )


def test_a_string_object_of_known_type_is_joined_where_it_is_translated() -> None:
    after = translate("std::string f(std::string s, char c) { return s + c; }", "f.C")
    assert "s + cstr(c)" in after and "char_joined" not in after
    before = translate("std::string f(std::string s) { return '#' + s; }", "f.C")
    assert "cstr(ord('#')) + s" in before


def test_what_the_translation_cannot_type_is_joined_when_it_runs() -> None:
    source = (
        "#include <map>\n#include <string>\n"
        "auto f(std::map<std::string, std::string> m) { return m[\"k\"] + '/'; }"
    )
    element = translate(source, "f.C")
    assert "char_joined(m['k'], ord('/'))" in element
    leading = translate(source.replace("m[\"k\"] + '/'", "'#' + m[\"k\"]"), "f.C")
    assert "char_joined(ord('#'), m['k'])" in leading


def test_a_vectors_element_type_is_known_so_a_character_is_written_as_text() -> None:
    source = "#include <vector>\nauto f(std::vector<std::string> v) { return v[0] + '/'; }"
    element = translate(source, "f.C")
    assert "v[0] + cstr(ord('/'))" in element and "char_joined" not in element
    leading = translate(source.replace("v[0] + '/'", "'#' + v[1]"), "f.C")
    assert "cstr(ord('#')) + v[1]" in leading and "char_joined" not in leading


def test_numbers_and_pointers_are_added_as_they_were() -> None:
    numbers = translate("int f(int n, char c) { return n + c + 'a'; }", "f.C")
    assert "char_joined" not in numbers and "cstr" not in numbers
    moved = translate("const char *f(const char *p, char c) { return p + c; }", "f.C")
    assert "char_joined" not in moved
    taken = translate("int f(std::string s, char c) { return s[0] - c; }", "f.C")
    assert "char_joined" not in taken and "cstr" not in taken


def test_the_runtime_joins_text_and_adds_everything_else() -> None:
    held = string("a.root")
    assert str(char_joined(held, ord("/"))) == "a.root/" == char_joined("a.root", np.int8(47))
    assert str(char_joined(ord("#"), held)) == "#a.root" and char_joined(35, "t") == "#t"
    assert char_joined(2, ord("a")) == 99 and char_joined(ord("a"), 0.5) == 97.5
