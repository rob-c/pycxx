"""A smart pointer's ``release()``: the pointer it answers, and the nothing it holds after.

``std::unique_ptr<T>::release()`` hands the pointer over and leaves the holder empty, so
``get()`` answers null afterwards - the shape the memory probe's ``up-release`` case
measures, and what a program keeping the raw pointer to delete it itself writes.
"""

from __future__ import annotations

from pycxx import run_source


def test_release_answers_the_pointer_and_empties_the_holder(capsys) -> None:
    """``S* raw = up.release()`` gives ``raw`` the object and ``up`` nothing: the holder is
    emptied as the value is taken, so ``up.get()`` answers null - what the program that
    deletes the raw pointer itself depends on."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} };
    void p() {
      std::unique_ptr<S> up(new S(3));
      S* raw = up.release();
      printf("%d %d\n", raw->v, up.get() == nullptr);
      delete raw;
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "3 1\n"


def test_release_as_a_statement_empties_the_holder(capsys) -> None:
    """``up.release();`` on its own gives up the pointer the same way: nothing is held
    afterwards, which a later ``get()`` - or a destructor that finds the holder
    empty - observes."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} };
    void p() {
      std::unique_ptr<S> up(new S(3));
      up.release();
      printf("%d\n", up.get() == nullptr);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n"


def test_swap_as_a_statement_exchanges_what_the_two_holders_hold(capsys) -> None:
    """``p.swap(q)``: the object each holds goes to the other, which is what a program that
    rebinds a raw pointer through a loop - ``x.BindRawPtr(other.get()); ptr.swap(other)`` -
    depends on, and what a bare call statement would otherwise drop."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} };
    void p() {
      std::shared_ptr<S> first = std::make_shared<S>(3);
      std::shared_ptr<S> second = std::make_shared<S>(4);
      first.swap(second);
      printf("%d %d\n", first->v, second->v);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "4 3\n"


def test_swap_through_a_holder_no_name_is_still_the_exchange(capsys) -> None:
    """A holder reached through a pointer is no name Python rebinds in one statement, so the
    object goes through a temporary and each member is stored in turn - the exchange all the
    same."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x): v(x) {} };
    struct Two {
      std::shared_ptr<S> a;
      std::shared_ptr<S> b;
    };
    void p() {
      Two one;
      one.a = std::make_shared<S>(3);
      one.b = std::make_shared<S>(4);
      Two *held = &one;
      held->a.swap(held->b);
      printf("%d %d\n", one.a->v, one.b->v);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "4 3\n"
