"""A character array is sized with the NUL that ends it, and a find compares with ``end()``.

Both are readings only a C++ compiler gets right: ``std::size`` of a ``const char x[]``
counts the array's extent - its characters *and* the NUL - while ``std::size`` of a
``std::string`` counts its characters alone; and ``std::find`` answers an iterator that
``!= c.end()`` asks whether the search found anything at all.
"""

from __future__ import annotations

from pycxx import run_source

PROGRAM = """
#include <algorithm>
#include <iostream>
#include <iterator>
#include <vector>
"""


def printed(capsys, body: str) -> str:
    run_source(f"{PROGRAM}\nvoid f() {{ {body} std::cout << std::endl; }}\n", "f.C")
    return capsys.readouterr().out.strip()


def test_std_size_of_a_character_array_counts_the_nul_that_ends_it(capsys):
    body = """
   const char fromLiteral[] = "abc";
   char fromSize[8] = "abc";
   std::string ofString("abc");
   std::cout << std::size(fromLiteral) << " " << std::size(fromSize) << " "
             << std::size(ofString) << " ";
"""
    assert printed(capsys, body) == "4 8 3"


def test_a_character_array_initialised_one_character_at_a_time_is_sized_by_its_declaration(capsys):
    body = """
   char spelled[4] = {'a', 'b', 0, 0};
   char unsized[] = {'a', 'b', 0};
   std::cout << std::size(spelled) << " " << std::size(unsized) << " " << spelled;
"""
    assert printed(capsys, body) == "4 3 ab"


def test_a_position_a_find_answers_is_told_from_the_containers_end(capsys):
    body = """
   std::vector<int> v{1, 2, 3};
   bool missing = std::find(v.begin(), v.end(), 9) != v.end();
   bool found = std::find(v.begin(), v.end(), 2) != v.end();
   std::cout << missing << " " << found << " ";
"""
    assert printed(capsys, body) == "0 1"


def test_a_find_that_answers_the_end_is_the_same_place_as_the_containers_end(capsys):
    body = """
   std::vector<int> v{4, 5};
   bool atEnd = std::find(v.begin(), v.end(), 9) == v.end();
   std::cout << atEnd << " ";
"""
    assert printed(capsys, body) == "1"
