"""A value given away: the name that held it is empty afterwards, and so is its memory.

C++ hands an owning pointer on with ``std::move``, and the moved-from holder is null
from then on: the callee's destructor is what destroys the object, not the caller's.
A ``reset()`` empties a holder at once, destroying what it held there and then - not
as its scope ends - which is what a program reusing the memory or reopening the file
the object wrote depends on. And a holder set to ``nullptr`` is the null pointer,
whatever class the kit keeps that pointer as, rather than a fresh object of it built
out of nothing.
"""

from __future__ import annotations

import re

from pycxx import Dialect, run_source, translate


def test_a_moved_from_local_is_empty_after_the_call(capsys) -> None:
    """``take(std::move(up))``: the callee's parameter owns the object, so the caller's
    holder is null afterwards - ``up.get() == nullptr`` - and it is the callee's
    destructor, not the caller's scope end, that destroys the object."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} ~S() { printf("gone\n"); } };
    struct Holder {
      void take(std::unique_ptr<S> p) { printf("took %d\n", p->v); }
    };
    void p() {
      std::unique_ptr<S> up(new S(3));
      Holder h;
      h.take(std::move(up));
      printf("%d\n", up.get() == nullptr);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "took 3\ngone\n1\n"


def test_a_moved_from_local_is_emptied_for_a_librarys_function_too() -> None:
    """The name the moved pointer was written to is set to nothing as the call returns, so
    that what a later statement or the scope's end asks of it finds an empty holder."""
    python = translate(r"""
    #include <memory>
    struct S { int v; S(int x): v(x) {} };
    void take(std::unique_ptr<S> p);
    void p() {
      std::unique_ptr<S> up(new S(3));
      take(std::move(up));
      unsigned long n = sizeof(up);
    }
    """, "p.C")
    lines = [line.strip() for line in python.splitlines()]
    assert "take(CXX.std.move(up))" in lines
    assert lines[lines.index("take(CXX.std.move(up))") + 1] == "up = None"


def test_a_pointer_a_reference_takes_is_not_moved_from(capsys) -> None:
    """``std::move`` into a reference parameter moves nothing: the reference binds to the
    holder itself, which still holds its object when the call returns."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} };
    void look(const std::unique_ptr<S> &p) { printf("looked %d\n", p->v); }
    void p() {
      std::unique_ptr<S> up(new S(3));
      look(std::move(up));
      printf("%d\n", up.get() == nullptr);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "looked 3\n0\n"


def test_reset_destroys_what_the_holder_held_there_and_then(capsys) -> None:
    """``p.reset()`` destroys the pointee before the next statement runs, even while
    something else still names it: C++ ends the object's life there and then."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} ~S() { printf("gone %d\n", v); } };
    S *g_kept = nullptr;
    void keep(S *v) { g_kept = v; }
    void p() {
      std::unique_ptr<S> up(new S(3));
      keep(up.get());
      up.reset();
      printf("emptied\n");
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "gone 3\nemptied\n"


def test_reset_with_a_new_object_destroys_the_old_one_and_holds_the_new(capsys) -> None:
    """``p.reset(new S(4))``: the old pointee destroyed, the new one held - and destroyed
    as the scope ends."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} ~S() { printf("gone %d\n", v); } };
    void p() {
      std::unique_ptr<S> up(new S(3));
      up.reset(new S(4));
      printf("holding %d\n", up->v);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "gone 3\nholding 4\ngone 4\n"


LIB = Dialect(
    name="lib",
    translator="lib-translator",
    class_pattern=re.compile(r"^Lib[A-Z]\w*$"),
    type_namespaces=frozenset({"Lib"}),
    host="LIB",
    host_namespace="Lib",
    runtime="lib_runtime",
    runtime_names=frozenset(),
    #: ``LibWriter::Make()`` gives a ``LibWriter`` back: what the kit keeps as the object.
    method_returns={("LibWriter", "Make"): "LibWriter"},
)


def test_a_zero_into_a_librarys_class_is_not_the_null_keyword() -> None:
    """``v = 0`` where ``v`` is a library's object: the zero is a value that class's own
    assignment takes - ``TVectorT::operator=(Element)``, which portfolio.C sets a whole
    vector through - while ``w = nullptr`` of the same class is the null it always is,
    which only a pointer or the null keyword makes of a zero."""
    zero = translate(r"""
    void f() {
      LibWriter v = LibWriter::Make();
      v = 0;
    }
    """, "f.C", LIB)
    assert "v = None" not in zero and "v = 0" in zero
    null = translate(r"""
    void f() {
      LibWriter w = LibWriter::Make();
      w = nullptr;
    }
    """, "f.C", LIB)
    assert "w = None" in null


def test_a_pointer_of_a_librarys_class_set_to_null_is_null() -> None:
    """``writer = nullptr`` of a holder the kit keeps as the object itself is the null
    pointer - ``None`` - not a new object of that class built out of nothing, which is
    what ``ROOT.RNTupleWriter(None)`` would be."""
    python = translate(r"""
    void f() {
      auto w = LibWriter::Make();
      w = nullptr;
    }
    """, "f.C", LIB)
    assert "w = None" in python
    assert "LibWriter(None)" not in python



def test_a_float_literal_is_a_float_in_the_arithmetic_it_is_part_of(capsys) -> None:
    """``0.1f`` is the nearest ``float`` to a tenth, not a double's: ``*i * 0.1f`` is C++'s
    single-precision product, which equals the float ``0.2f`` stored beside it - the double
    product is a hair less, as ntuple_processor_join's join fields measure."""
    source = r"""
    #include <cstdio>
    void q(float *i, float *a) { printf("%d\\n", *i * 0.1f == *a); }
    void p() {
      float i = 2.0f, a = 0.2f;
      q(&i, &a);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\\n"
    python = translate("void q(float *i) { double d = *i * 0.1f; }", "q.C")
    assert "f32(0.1)" in python


def test_a_lambda_that_gives_a_holder_away_says_nonlocal():
    """The emptied holder is an assignment, so a ``[&]`` lambda's body says ``nonlocal``.

    Without it Python keeps ``up = None`` to the lambda, the caller's holder still holds
    the object the callee now owns, and its destructor runs twice.
    """
    python = translate(r"""
    #include <memory>
    struct S { int v; S(int x): v(x) {} };
    void take(std::unique_ptr<S> p);
    void p() {
      std::unique_ptr<S> up(new S(3));
      auto f = [&]() { take(std::move(up)); };
      f();
    }
    """, "p.C")
    lines = [line.strip() for line in python.splitlines()]
    assert "take(CXX.std.move(up))" in lines
    assert "nonlocal up" in lines


def test_moving_a_vector_leaves_the_source_empty(capsys) -> None:
    """``std::vector<int> w = std::move(v)``: the source's storage moves to ``w``, so ``v`` is
    empty afterwards and ``w`` holds every element."""
    run_source(
        r"""
        #include <cstdio>
        #include <vector>
        void m() {
          std::vector<int> v{1, 2, 3};
          std::vector<int> w = std::move(v);
          printf("%d %d\n", (int)v.empty(), (int)w.size());
        }
        """,
        "m.C",
    )
    assert capsys.readouterr().out == "1 3\n"
