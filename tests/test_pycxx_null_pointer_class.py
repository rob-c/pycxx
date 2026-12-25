"""``(T *)0`` is a null pointer *to T*: the class is what chooses between two overloads."""

from __future__ import annotations

from pycxx import run_source, translate

PROGRAM = """
#include <cstdio>
struct First { int one; };
struct Second { int two; };
First *create(const First *) { First *made = new First(); made->one = 1; return made; }
Second *create(const Second *) { Second *made = new Second(); made->two = 2; return made; }
void n() {
  Second *made = create((Second *)0);
  printf("%d\\n", made->two);
}
"""


def test_a_null_pointer_cast_keeps_the_class_it_named() -> None:
    """Both overloads take a pointer, so a bare ``None`` fits either and the first of them
    would take the call - ``create(const First *)``, handing back an object with no ``two``.
    The cast's class is the argument's type, and the callee is still given a null pointer."""
    python = translate(PROGRAM, "n.C")
    assert "create(null_of('Second'))" in python
    assert "create(None)" not in python


def test_the_overload_for_the_class_a_null_pointer_names_is_the_one_that_runs(capsys) -> None:
    run_source(PROGRAM, "n.C")
    assert capsys.readouterr().out == "2\n"


def test_a_null_pointer_is_still_what_a_function_of_one_takes() -> None:
    """A pointer cast from anything else is passed as it was: only a null is named."""
    python = translate(
        """
        struct Held { int value; };
        Held *pass(Held *given) { return given; }
        void n() {
          Held held;
          Held *same = pass(&held);
        }
        """,
        "n.C",
    )
    assert "pass_(held)" in python
    assert "null_of" not in python


def test_a_null_pointer_cast_keeps_the_const_the_cast_wrote() -> None:
    """``(const T *)0`` and ``(T *)0`` name the same class, and C++ still calls a different
    overload for each: ``g(T *)`` is exact for the second, and only a qualification conversion
    for the first. The class the dispatcher ranks is spelled with the cast's ``const``, which
    is what ``roottest/cling/const/runConst.C`` needs to print its two legends."""
    python = translate(
        """
        struct Thing { int value; };
        const Thing *g(const Thing *arg) { return arg; }
        Thing *g(Thing *arg) { return arg; }
        void n() {
          g((const Thing *)0);
          g((Thing *)0);
        }
        """,
        "n.C",
    )
    assert "g(null_of('const Thing'))" in python
    assert "g(null_of('Thing'))" in python

QUALIFIED = """
#include <cstdio>
struct Thing { int value; };
const Thing *g(const Thing *arg) { printf("const Thing\\n"); return arg; }
Thing *g(Thing *arg) { printf("Thing\\n"); return arg; }
void n() {
  g((const Thing *)0);
  g((Thing *)0);
}
"""


def test_the_overloads_a_const_and_a_plain_null_reach_print_their_own_legends(capsys) -> None:
    """The whole point of keeping the cast's ``const``: a program that prints which overload
    took each call says ``const Thing`` first and ``Thing`` second, as ROOT's own answer does."""
    run_source(QUALIFIED, "n.C")
    assert capsys.readouterr().out == "const Thing\nThing\n"
