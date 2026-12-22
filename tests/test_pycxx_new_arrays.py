"""Arrays made by ``new`` with the values they begin with.

What is expected here is what clang 17 prints of the same program compiled.
"""

from __future__ import annotations

import pytest

from pycxx import run_source
from pycxx.runtime.namespace import DECLARED

PROGRAM = r"""
#include <cstdio>
struct P { int x; P(int a = 0) : x(a) {} };
void arrays() {
   int n = 4, seven = 7;
   int *a = new int[n]{3, 4};
   double *b = new double[2]{1.5, n + 0.25};
   int *none = new int[2]{};
   double (*rows)[2] = new double[2][2]{{1, 2}, {3}};
   const char **names = new const char *[2]{"one", "two"};
   int **to = new int *[2]{&seven, nullptr};
   P *made = new P[3]{P(5), P(6)};
   printf("%d %d %d %d\n", a[0], a[1], a[2], a[3]);
   printf("%g %g %d\n", b[0], b[1], none[0] + none[1]);
   printf("%g %g %g %g\n", rows[0][0], rows[0][1], rows[1][0], rows[1][1]);
   printf("%s %s %d %d\n", names[0], names[1], *to[0], to[1] == nullptr);
   printf("%d %d %d\n", made[0].x, made[1].x, made[2].x);
}
"""


def test_an_array_made_with_values_begins_with_them(capsys: pytest.CaptureFixture[str]) -> None:
    run_source(PROGRAM, "arrays.C")
    assert capsys.readouterr().out == (
        "3 4 0 0\n1.5 4.25 0\n1 2 3 0\none two 7 1\n5 6 0\n"
    )


<<<<<<< HEAD
#: Placement new writes into memory a program already holds: a slot of an array, an object's
#: cell, a ``void *`` a library handed on. What clang 17 prints of it compiled is expected.
PLACED = r"""
#include <cstdio>
#include <new>
#include <string>

struct Spot {
   int a = 1;
   Spot() {}
   Spot(int v) : a(v) {}
};

void placed() {
   Spot *slots = new Spot[2];
   new (&slots[1]) Spot(7);
   printf("%d %d\n", slots[0].a, slots[1].a);
   int *numbers = new int[2]{0, 0};
   new (&numbers[1]) int(42);
   printf("%d %d\n", numbers[0], numbers[1]);
   std::string *texts = new std::string[2];
   new (texts) std::string("built");
   printf("%s\n", texts[0].c_str());
}
"""


def test_placement_new_writes_the_object_into_the_memory_it_is_given(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``new (&slots[1]) Spot(7)``, ``new (&numbers[1]) int(42)``: the slot takes the built
    value, the rest of the array kept - and no cell is made of it, the memory being there."""
    run_source(PLACED, "placed.C")
    assert capsys.readouterr().out == "1 7\n0 42\nbuilt\n"


#: The same placement new through a ``void *``: the memory is a value's cell here, as a field's
#: ``ConstructValue(void *where)`` is handed one. What clang 17 prints of it compiled is expected.
BUILT_THROUGH_A_POINTER = r"""
#include <cstdio>
#include <new>
#include <string>

void build(std::string *where) { new (where) std::string("built"); }
void build_number(int *where) { new (where) int(9); }

void built() {
   std::string text;
   build(&text);
   printf("%s\n", text.c_str());
   int number = 0;
   build_number(&number);
   printf("%d\n", number);
}
"""


def test_placement_new_through_a_pointer_writes_the_value_it_points_at(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``new (where) T(args)`` where ``where`` is no element of an array: ``T`` built and
    stored in the memory the pointer designates, which is the cell the value lives in - so
    the variable it points at holds the object once the call returns, as C++'s does."""
    run_source(BUILT_THROUGH_A_POINTER, "built.C")
    assert capsys.readouterr().out == "built\n9\n"


def test_an_array_a_pointer_is_to_is_compared_with_zero_as_the_pointer() -> None:
    """``if (p == 0) return;`` asks whether ``p`` points anywhere: the array it is to is many
    numbers, each of them compared with 0 were it taken for what it holds."""
    run_source(
        """
class Hit { public: int n; int *p;
  Hit() { p = 0; n = 0; }
  Hit(const Hit &from) { n = from.n; p = 0; if (from.p == 0) return;
    p = new int[n]; for (int j = 0; j < n; j++) p[j] = from.p[j]; } };
int copied() { Hit a; a.n = 3; a.p = new int[3]; a.p[1] = 4; Hit b(a); Hit c; Hit d(c);
  int *q = a.p; return q == 0 || !(d.p == 0) || 0 == b.p ? -1 : b.p[1]; }
""",
        "hits.cxx",
    )
    assert DECLARED["copied"]() == 4
