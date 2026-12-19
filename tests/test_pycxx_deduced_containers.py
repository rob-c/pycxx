"""Containers declared with no element type, which C++17 deduces: what a program prints of them."""

from __future__ import annotations

import pytest

from pycxx import run_program, run_source, translate
from pycxx.std.containers import TEMPLATES

#: Each line is what ROOT, whose compiler is Clang, prints of the same program.
PROGRAM = r"""
#include <array>
#include <cstdio>
#include <deque>
#include <set>
#include <string>
#include <vector>

int main() {
   std::vector v{1, 2, 3};
   std::vector w{1.5, 2.5};
   w.push_back(4);
   std::vector u = {7, 8};
   std::array a{4, 5};
   std::set q{3, 1, 2};
   std::deque<std::vector<int>> n{std::vector{1, 2}, std::vector{3}};
   printf("%zu %g %zu %zu %zu %d\n", v.size(), w[2], u.size(), a.size(), q.size(), n[1][0]);
   std::vector copied{v};
   std::vector also(v);
   std::vector range(v.begin(), v.end());
   std::vector same(3, 2.5);
   std::vector<std::vector<int>> held{v};
   copied.push_back(9);
   printf("%zu %zu %zu %zu %g %zu %zu\n", v.size(), copied.size(), also.size(), range.size(),
          same[2], held.size(), held[0].size());
   std::vector words{"a", "b"};
   for (auto word : words) printf("%s ", word);
   printf("\n");
   return 0;
}
"""


def test_a_container_declared_without_its_element_type_is_one_of_what_it_is_given(
    tmp_path, capsys
) -> None:
    source = tmp_path / "deduced.cxx"
    source.write_text(PROGRAM)
    run_program([source], use_cache=False)
    assert capsys.readouterr().out == "3 4 2 2 3 3\n3 4 3 3 2.5 1 3\na b \n"


@pytest.mark.parametrize(
    ("declared", "made"),
    [
        ("std::vector v{1, 2}", "std.vector['int']([1, 2])"),
        ("std::vector v{1, 2.5}", "std.vector([1, 2.5])"),
        ("std::vector v{made(), made()}", "std.vector([CXX.made(), CXX.made()])"),
        ("std::array v{made(), made()}", "= [CXX.made(), CXX.made()]"),
        ("std::vector v{1, made()}", "std.vector([1, CXX.made()])"),
        ("std::vector v(2, made())", "std.vector(2, CXX.made())"),
    ],
)
def test_what_cannot_be_told_from_the_text_is_left_for_the_values(declared: str, made: str) -> None:
    assert made in translate(f"int main() {{ {declared}; return 0; }}")


def test_values_no_number_and_no_string_are_held_as_pointers_are() -> None:
    class Thing:
        pass

    one, two = Thing(), Thing()
    made = TEMPLATES["vector"]([one, two])
    assert type(made).__cpp_name__ == "vector<Thing*>"
    assert made[0] is one and made.size() == 2


def test_a_count_a_container_answers_has_a_type_of_its_own(capsys) -> None:
    """``auto n = v.size()`` is a ``size_type`` - ``unsigned long`` - so ``decltype(n) m{}``
    declares a number and not a ``None``: a count is read, stepped and printed as one."""
    source = r"""
    #include <cstdio>
    #include <string>
    #include <vector>
    void p() {
       std::vector<int> v{1, 2, 3};
       std::string text("ab");
       auto n = v.size();
       decltype(n) m{};
       m++;
       auto k = text.length();
       decltype(k) j{};
       j += 2;
       printf("%lu %lu %lu %lu\n", static_cast<unsigned long>(n), static_cast<unsigned long>(m),
              static_cast<unsigned long>(k), static_cast<unsigned long>(j));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "3 1 2 2\n"
