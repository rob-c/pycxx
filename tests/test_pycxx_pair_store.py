"""``p = {a, b}`` - and ``*p = q`` - of a ``std::pair``: the pair the object already is.

A pair is an object, not a tuple-bound value here: C++'s ``operator=`` fills the two members
of the pair the name stands for, so a reference handed a pair fills the caller's, and a pair
reached through a pointer fills the one the pointer points at.
"""

from __future__ import annotations

from pycxx import run_source


def test_a_braced_store_fills_the_pair_a_reference_parameter_names(capsys) -> None:
    """``void take(std::pair<int, double> &r) { r = {1, 2.5}; }``: Python has no reference, so
    the parameter is the caller's pair itself and the store fills its two members - which is
    what the caller reads afterwards."""
    source = r"""
    #include <utility>
    #include <cstdio>
    void take(std::pair<int, double> &r) { r = {1, 2.5}; }
    void p() {
      std::pair<int, double> pair;
      take(pair);
      printf("%d %.1f\n", pair.first, pair.second);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 2.5\n"


def test_a_pair_stored_through_a_pointer_fills_the_pair_it_points_at(capsys) -> None:
    """``*held = other``: the pair ``held`` points at takes the other's two members, and it is
    that object - not a new one - that a later read of the name sees."""
    source = r"""
    #include <utility>
    #include <cstdio>
    void p() {
      std::pair<int, double> pair;
      std::pair<int, double> other(3, 4.5);
      std::pair<int, double> *held = &pair;
      *held = other;
      printf("%d %.1f %d %.1f\n", pair.first, pair.second, other.first, other.second);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "3 4.5 3 4.5\n"
