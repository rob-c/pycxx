"""A ``for`` loop whose bound changes as it runs - and not by its body's own assignment.

``for (int i = 0; i < n; ++i)`` is a ``range`` only where ``n`` stays what it was. Each of these
counts its turns, and what is expected is what Clang's program counts.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from pycxx import run_program, translate
from pycxx.dialect import Dialect

#: A loop that is to end as the bound comes down to meet the counter, one to a line.
LOOPS = {
    "a member": "S s; for (int i = 0; i < s.n; ++i) { s.n--; ++t; }",
    "a method": "S s; for (int i = 0; i < s.n; ++i) { s.cut(); ++t; }",
    "a member through a pointer": "S s, *p = &s; for (int i = 0; i < p->n; ++i) { --p->n; ++t; }",
    "a global of a function's": "global = 8; for (int i = 0; i < global; ++i) { less(); ++t; }",
    "a global two functions down": "global = 8; for (int i = 0; i < global; ++i) { deep(1); ++t; }",
    "an argument by reference": "int m = 8; for (int i = 0; i < m; ++i) { down(m); ++t; }",
    "an argument by pointer": "int m = 8; for (int i = 0; i < m; ++i) { drop(&m); ++t; }",
    "a pointer made before": "int m = 8, *p = &m; for (int i = 0; i < m; ++i) { --*p; ++t; }",
    "what a pointer points at": "int m = 8, *p = &m; for (int i = 0; i < *p; ++i) { --*p; ++t; }",
    "a reference": "int k = 8; int &r = k; for (int i = 0; i < k; ++i) { r--; ++t; }",
    "a reference to a reference":
        "int k = 8; int &r = k; int &q = r; for (int i = 0; i < k; ++i) { q--; ++t; }",
    "a lambda": "int z = 8; auto f = [&]() { --z; }; for (int i = 0; i < z; ++i) { f(); ++t; }",
    "an element": "int a[2] = {8, 0}; for (int i = 0; i < a[0]; ++i) { a[0]--; ++t; }",
    "an element of an argument":
        "int a[2] = {8, 0}; for (int i = 0; i < a[0]; ++i) { first(a); ++t; }",
    "a container of a member":
        "B b; b.v.resize(8); for (int i = 0; i < (int)b.v.size(); ++i) { b.v.pop_back(); ++t; }",
    "a container of a method's":
        "B b; b.v.resize(8); for (int i = 0; i < (int)b.v.size(); ++i) { b.pop(); ++t; }",
    "an operator": "S s; for (int i = 0; i < s.n; ++i) { s += 1; ++t; }",
    "a constructor": "global = 8; for (int i = 0; i < global; ++i) { Cut c(1); ++t; }",
    "a function pointer": "global = 8; Fn fn = less; for (int i = 0; i < global; ++i)"
                          " { fn(); ++t; }",
    "what another function gives": "global = 8; for (int i = 0; i < global; ++i)"
                                   " { which()(); ++t; }",
    "a stream": "int m = 8; std::istringstream in(\"7 6 5 4 3\"); for (int i = 0; i < m; ++i)"
                " { in >> m; ++t; }",
    "the bound itself": "int m = 8; for (int i = 0; i < m--; ++i) ++t;",
    "the counter, by a reference":
        "for (int i = 0; i < 8; ++i) { int &r = i; ++r; ++t; }",
}  # fmt: skip

#: Around each of them, the functions and classes they use.
AROUND = r"""
#include <cstdio>
#include <sstream>
#include <vector>
int global = 8;
struct S { int n = 8; void cut() { --n; } S &operator+=(int by) { n -= by; return *this; } };
struct B { std::vector<int> v; void pop() { this->v.pop_back(); } };
struct Cut { Cut(int by) { global -= by; } };
void less() { --global; }
void deep(int again) { if (again) deep(again - 1); else less(); }
void down(int &k) { --k; }
void drop(int *k) { --*k; }
void first(int *a) { a[0]--; }
using Fn = void (*)();
Fn which() { return less; }
int main() { int t = 0; LOOP printf("%d\n", t); return 0; }
"""


@pytest.mark.parametrize("what", LOOPS)
def test_a_bound_that_something_changes_is_asked_every_turn(
    what: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "loop.cpp"
    source.write_text(AROUND.replace("LOOP", LOOPS[what]))
    run_program([source], use_cache=False)
    assert capfd.readouterr().out == "4\n"


@pytest.mark.parametrize("loop", [
    "for (int i = 0; i < n; ++i) use(i);",  # whose own ``n`` is another
    "S s; for (int i = 0; i < s.n; ++i) use(i);",
    "std::vector<int> v(3); for (int i = 0; i < v.size(); ++i) use(v.at(i));",
    "int a[3]; for (int i = 0; i < n; ++i) first(a);",
])  # fmt: skip
def test_a_bound_that_nothing_changes_is_still_a_range(loop: str) -> None:
    around = AROUND.replace("int main()", "void use(int k) { int n = k; n++; }\nint main()")
    made = translate(around.replace("LOOP", "int n = 5; " + loop))
    assert "for i in range(0, " in made


#: A library whose ``Read`` writes into what ``Keep`` was given the address of, and whose
#: ``Follower`` is a variable it writes into unasked.
READING = replace(Dialect(), refilling=frozenset({"Read"}), refilled=frozenset({"Follower"}))


@pytest.mark.parametrize(("loop", "asked"), [
    ("int n; store.Keep(&n); for (int i = 0; i < n; ++i) store.Read(i);", "i < n.value"),
    ("int a[2]; store.Keep(a); for (int i = 0; i < a[0]; ++i) store.Read(i);", "i < a[0]"),
    ("S s; store.Keep(&s.n); for (int i = 0; i < s.n; ++i) store.Read(i);", "i < s.n"),
    ("Follower f(store); for (int i = 0; i < *f; ++i) store.Read(i);", "i < "),
    ("int n; store.Keep(&n); for (int i = 0; i < n; ++i) store.Fill(i);", ""),
    ("int n = 5; for (int i = 0; i < n; ++i) store.Read(i);", ""),
])  # fmt: skip
def test_a_variable_a_library_was_given_the_address_of_is_asked_after_it_reads(
    loop: str, asked: str
) -> None:
    made = translate(f"struct S {{ int n; }};\nvoid f(Store &store) {{ {loop} }}", "f.C", READING)
    assert (f"while {asked}" in made) if asked else ("for i in range(0, " in made)
