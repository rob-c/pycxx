"""``p = {a, b}`` - and ``*p = q`` - of a ``std::pair``: the pair the object already is.

A pair is an object, not a tuple-bound value here: C++'s ``operator=`` fills the two members
of the pair the name stands for, so a reference handed a pair fills the caller's, and a pair
reached through a pointer fills the one the pointer points at.
"""

from __future__ import annotations

from pycxx import run_source, translate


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


def test_a_pair_made_by_a_declaration_fills_the_pair_a_store_names(capsys) -> None:
    """The two classes that stand for a pair - the runtime's container one and the plain one
    a declaration makes - are the one C++ type, so a store fills either from the other, which
    is what ``*p = {1, 2.0}`` of a field's pair does."""
    source = r"""
    #include <utility>
    #include <cstdio>
    void p() {
      std::pair<int, double> held;
      std::pair<int, double> *where = &held;
      *where = {5, 6.5};
      printf("%d %.1f\n", held.first, held.second);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5 6.5\n"


def test_a_container_fills_from_a_container_of_its_own_kind() -> None:
    """``*p = RVec<RVec<float>>{...}`` of a field the file spells
    ``std::vector<std::vector<float>>``: an ``RVec`` is the engine's vector in pyroot's
    hands, a subclass of the class the same C++ type is built as, so the container the
    store names takes the other's elements - which is what ``ntuple_show``'s ``RVec``
    case writes."""
    from pycxx.std.containers import std
    from pycxx.std.references import assign_into

    target = std.vector["std::vector<float>"]()
    held_class = type("RVec<vector<float>>", (type(target),), {"__slots__": ()})
    held = held_class([std.vector["float"]([0.5, 1.5])])
    assign_into(target, held)
    assert [list(inner) for inner in target] == [[0.5, 1.5]]


def test_a_default_constructed_pair_is_built_with_its_two_declared_types(capsys) -> None:
    """``std::pair<float, int> held;`` is a pair *of those two types* before anything is stored
    in it - a bare ``Pair()`` would leave each member untyped, and the reads of them are the
    types the declaration gave."""
    source = r"""
    #include <utility>
    #include <cstdio>
    void p() {
      std::pair<float, int> held;
      held.first = 1.5f;
      held.second = 7;
      printf("%.1f %d\n", held.first, held.second);
    }
    """
    python = translate(source, "p.C")
    assert "std.pair['float', 'int']()" in python
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1.5 7\n"
