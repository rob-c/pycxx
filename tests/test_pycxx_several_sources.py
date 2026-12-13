"""A program of several sources that share a header: each class of it is one class.

The four files are a program Clang compiles, and :data:`PRINTED` what it prints.
"""

from __future__ import annotations

from itertools import permutations
from pathlib import Path

import pytest

from pycxx import run_program, translate
from pycxx.runtime.linkage import completed, same_class

HEADER = r"""
#ifndef SHAPE_H
#define SHAPE_H
struct Shape {
   Shape();
   Shape(double s);
   ~Shape();
   double area() const;
   double twice() const { return 2 * area(); }
   static int made;
   static Shape unit();
   bool operator<(const Shape &o) const;
   virtual const char *name() const;
   double side = 3;
};
struct Square : public Shape {
   Square(double s);
   const char *name() const override;
};
namespace deep { class Inner { public: int get(); int v = 4; }; }
#endif
"""

SOURCES = {
    "main.cxx": r"""
#include "shape.h"
#include <cstdio>
void use(Shape &s) { printf("%s %g %g\n", s.name(), s.area(), s.twice()); }
int main() {
   {
      Shape a, b(2);
      use(a);
      use(b);
      Square q(5);
      use(q);
      printf("%d %d\n", Shape::made, (int)(b < a));
   }
   Shape u = Shape::unit();
   deep::Inner i;
   printf("%g %d %d\n", u.area(), i.get(), Shape::made);
   return 0;
}
""",
    "shape.cxx": r"""
#include "shape.h"
int Shape::made = 10;
Shape::Shape() { ++made; }
Shape::Shape(double s) : side(s) { ++made; }
Shape::~Shape() { --made; }
double Shape::area() const { return side * side; }
Shape Shape::unit() { return Shape(1); }
bool Shape::operator<(const Shape &o) const { return side < o.side; }
const char *Shape::name() const { return "shape"; }
""",
    "square.cxx": r"""
#include "shape.h"
Square::Square(double s) : Shape(s) {}
const char *Square::name() const { return "square"; }
namespace deep { int Inner::get() { return v; } }
""",
}

PRINTED = """shape 9 18
shape 4 8
square 25 50
13 1
1 4 11
"""


def _written(folder: Path, sources: dict[str, str]) -> None:
    (folder / "shape.h").write_text(HEADER)
    for name, text in sources.items():
        (folder / name).write_text(text)


@pytest.mark.parametrize("order", list(permutations(SOURCES)))
def test_what_one_source_declares_another_defines_whatever_their_order(
    order: tuple[str, ...], tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _written(tmp_path, SOURCES)
    run_program([tmp_path / name for name in order], use_cache=False)
    assert capfd.readouterr().out == PRINTED


def test_an_object_made_as_a_later_source_starts_is_of_the_one_class(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """``Shape first(4);`` of the second source, asked a method the first defines."""
    extra = SOURCES["square.cxx"] + """
Shape first(4);
int main() { printf("%g\\n", first.area()); return 0; }
"""
    _written(tmp_path, {"shape.cxx": SOURCES["shape.cxx"], "square.cxx": extra})
    run_program([tmp_path / "shape.cxx", tmp_path / "square.cxx"], use_cache=False)
    assert capfd.readouterr().out == "16\n"


def test_a_source_says_what_it_writes_a_stand_in_for() -> None:
    made = translate("""
        struct A {
            A(int x);
            A(const A &) = default;
            ~A();
            void shown();
            int one() { return 1; }
            int one(int x);
            static int counted;
            static int known;
        };
        int A::known = 3;
    """)
    assert "_cxx_elsewhere_ = ('__init__', 'counted', 'one')" in made
    assert "_cxx_elsewhere_" not in translate("struct A { A() {} int x; static const int n = 2; };")


def test_the_destructor_of_a_base_and_of_another_source_runs_as_a_scope_ends() -> None:
    made = translate("""
        struct Base { ~Base() {} };
        struct Derived : Base {};
        struct Other { ~Other(); };
        void f(Other *p) { Derived d; Other o; p->~Other(); }
    """)
    assert "d._destruct()" in made and "delete(o)" in made and "(lambda: delete(p))()" in made


def _class(layout: object, **members: object) -> type:
    return type("A", (), {"_cxx_layout_": layout, **members})


def test_only_the_class_of_one_name_and_layout_is_the_same() -> None:
    first = _class(("A", (), ()))
    assert same_class(first, _class(("A", (), ())))
    assert not same_class(first, first)
    assert not same_class(first, _class(("A", (), ("x",))))
    assert not same_class(first, type("B", (), {"_cxx_layout_": ("A", (), ())}))
    assert not same_class(type("A", (), {}), first) and not same_class(None, first)


def test_a_class_is_completed_and_what_it_has_is_kept() -> None:
    first = _class(1, _cxx_elsewhere_=("counted", "still"), counted=0, still=0, mine="first")
    second = _class(1, _cxx_elsewhere_=("still",), counted=7, still=0, mine="second", more="new")
    assert completed(first, second) is first
    assert (first.counted, first.still, first.mine, first.more) == (7, 0, "first", "new")
    assert vars(first)["_cxx_elsewhere_"] == ("still",)
