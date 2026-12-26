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


def test_a_pointer_cast_answers_the_object_the_pointer_stands_for(capsys) -> None:
    """``std::static_pointer_cast<T>(p)``: the object ``p`` points at, seen as a ``T*`` -
    which here is the object itself, so reading through the cast reads what was written
    through the pointer. ``ntuple_processor`` writes
    ``*std::static_pointer_cast<std::vector<float>>(y.GetPtr())`` for exactly this."""
    source = r"""
    #include <memory>
    #include <vector>
    #include <cstdio>
    void p() {
      std::vector<float> v;
      v.push_back(1.5f);
      void *raw = &v;
      std::vector<float> *cast = std::static_pointer_cast<std::vector<float>>(raw);
      printf("%.1f\n", (*cast)[0]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1.5\n"


def test_a_pointer_cast_naming_another_pointer_answers_that_pointer(capsys) -> None:
    """A cast between pointers to one object decides only the type the cast names, so
    ``dynamic_pointer_cast`` and ``const_pointer_cast`` answer the pointer handed in -
    comparing equal to it, which a program that branches on the cast's result reads."""
    source = r"""
    #include <memory>
    #include <vector>
    #include <cstdio>
    void p() {
      std::vector<float> v;
      void *raw = &v;
      void *dynamic = std::dynamic_pointer_cast<std::vector<float>>(raw);
      void *constant = std::const_pointer_cast<std::vector<float>>(raw);
      printf("%d %d\n", dynamic == raw, constant == raw);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 1\n"


def test_returning_a_unique_ptr_hands_over_the_object_it_held(capsys) -> None:
    """``return p`` of a ``std::unique_ptr`` hands the stored object over; a deep copy would
    leave the raw pointer taken before the return pointing at a discarded original."""
    source = r"""
    #include <memory>
    #include <cstdio>
    struct S { int v; S(int x) : v(x) {} };
    S *kept = nullptr;
    std::unique_ptr<S> make() {
      std::unique_ptr<S> p(new S(5));
      kept = p.get();
      return p;
    }
    void p() {
      auto held = make();
      held->v = 7;
      printf("%d %d\n", kept->v, held.get() == kept);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "7 1\n"
