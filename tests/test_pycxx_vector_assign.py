"""``std::vector`` made of, assigned and given ranges and counts, as Clang's library does."""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import run_program
from pycxx.std.containers import std
from pycxx.std.references import assign_into

PROGRAM = r"""
#include <cstdio>
#include <string>
#include <vector>
int main() {
   std::vector<int> v{9, 9}, w;
   v.assign(3, 7); printf("%zu %d %d\n", v.size(), v[0], v[2]);
   w.assign(v.begin() + 1, v.end()); printf("%zu %d\n", w.size(), w[1]);
   int a[4] = {1, 2, 3, 4};
   w.assign(a, a + 3); printf("%zu %d\n", w.size(), w[2]);
   w = {5, 6}; w.assign({1, 2, 3}); printf("%zu %d\n", w.size(), w[2]);
   v.assign(0, 1); printf("%zu\n", v.size());
   std::vector<std::string> s{"z"}, t;
   s.assign(2, "ab"); printf("%zu %s\n", s.size(), s[1].c_str());
   t.assign(s.begin(), s.end()); s[0] = "c"; printf("%zu %s\n", t.size(), t[0].c_str());
   std::vector<int> part(a, a + 3), middle(a + 1, a + 3), whole(a, a + 4), none(a + 4, a + 4);
   printf("%zu %zu %d %zu %zu\n", part.size(), middle.size(), middle[0], whole.size(), none.size());
   v = {8, 9}; v.insert(v.begin() + 1, a, a + 2); printf("%zu %d %d\n", v.size(), v[2], v[3]);
   return 0;
}
"""


def test_a_vector_is_assigned_a_count_of_one_value_a_range_or_a_list(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "assign.cpp"
    source.write_text(PROGRAM)
    run_program([source], use_cache=False)
    assert capfd.readouterr().out == "3 7 7\n2 7\n3 3\n3 3\n0\n2 ab\n2 ab\n" \
        "3 2 2 4 0\n4 2 9\n"


def test_a_container_of_c_strings_gives_back_text_and_one_of_strings_gives_strings() -> None:
    names = std.array["const char*", 3](["Jean", "Odile"])
    assert [type(name) for name in names] == [str, str, type(None)]  # the third was never set
    pointers = std.vector["char*"]()
    pointers.push_back(std.string("Fons"))
    assert (type(pointers[0]), pointers[0]) == (str, "Fons")
    assert type(pointers).__name__ == "vector<const char*>"
    assert std.vector[type(pointers).element] is type(pointers)
    assert type(std.vector["std::string"](["Rene"])[0]) is std.string


def test_one_container_of_a_kind_is_copied_element_by_element_into_another() -> None:
    """``s = t`` of two ``std::sets`` is C++'s copy assignment: the elements ``t`` holds go
    into the object ``s`` already is, so what else points at ``s`` sees them. A braced list
    given to a ``set`` was written that way already; a whole container of the same kind is
    the same store, and the kit's containers iterate their elements - a map's pairs among
    them - so every kind is copied by clearing and inserting.
    """
    first, second = std.set["float"]([1.0, 2.0]), std.set["float"]([3.0])
    assign_into(first, second)
    assert list(first) == [3.0]
    mapped, other = std.map["int", "double"]({1: 1.5}), std.map["int", "double"]({2: 2.5})
    assign_into(mapped, other)
    assert [(pair.first, pair.second) for pair in mapped] == [(2, 2.5)]
    held = std.multiset["float"]([1.0])
    assign_into(held, std.multiset["float"]([4.0, 4.0]))
    assert list(held) == [4.0, 4.0]
