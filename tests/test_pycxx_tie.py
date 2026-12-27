"""``std::tie`` hands the callee a place to write, and ``std::forward_as_tuple`` gathers."""

from __future__ import annotations

from pycxx import run_source


def test_tie_distributes_a_pair_into_declared_names(capsys) -> None:
    """``std::tie(a, b) = std::make_pair(1, 2)`` writes into the caller's variables - the
    cell-and-walrus idiom the text writers and the atomic exchanges use - and
    ``std::ignore`` takes its part and keeps nothing."""
    source = r"""
    #include <tuple>
    #include <utility>
    #include <cstdio>
    void p() {
       int a = 0, b = 0, c = 0;
       std::tie(a, b, std::ignore) = std::make_tuple(7, 8, 9);
       printf("%d %d %d\n", a, b, c);
       std::tie(a, b) = std::make_pair(a + 1, b + 1);
       printf("%d %d\n", a, b);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "7 8 0\n8 9\n"


def test_tie_writes_a_member_through_its_reference_not_a_walrus(capsys) -> None:
    """A member is not a walrus target, so ``std::tie(a, b)`` inside a method hands the
    callee an ``AttrRef`` for each member and the member is written in place."""
    source = r"""
    #include <tuple>
    #include <utility>
    #include <cstdio>
    struct S {
       int a = 0;
       int b = 0;
       void fill() {
          std::tie(a, b) = std::make_pair(4, 5);
       }
    };
    void p() {
       S s;
       s.fill();
       printf("%d %d\n", s.a, s.b);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "4 5\n"


def test_forward_as_tuple_gathers_the_arguments_of_the_call(capsys) -> None:
    """``std::forward_as_tuple(x, d)`` is the tuple of the arguments, which ``std::get``
    reads back - the gather of the call it is handed to."""
    source = r"""
    #include <tuple>
    #include <cstdio>
    void p() {
       int x = 5;
       double d = 2.5;
       auto t = std::forward_as_tuple(x, d);
       printf("%d %g\n", (int)std::get<1>(t), std::get<0>(t) * 1.0);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "2 5\n"
