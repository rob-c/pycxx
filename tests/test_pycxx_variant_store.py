"""``v = x`` of a ``std::variant``: C++'s ``operator=``, which copies into the variant.

A variant is an object, and its ``=`` is a member of it: the alternative the value is gets
copy-constructed into the storage the variant already has, the old one destroyed first. So
the name stays the same variant - what a pointer to it reads after the store reads the new
alternative - and a copy constructor that throws leaves that variant valueless, which is
what ``ntuple``'s ``rfield_variant`` asks ``valueless_by_exception()`` for.
"""

from __future__ import annotations

from pycxx import run_source


def test_a_store_into_a_variant_leaves_it_valueless_when_the_copy_throws(capsys) -> None:
    """``v = Thrower()``: the alternative is copied into ``v`` and the copy throws, so ``v``
    holds no alternative afterwards - C++ destroys the old alternative before it constructs
    the new one, and the failure leaves the variant empty rather than as it was."""
    source = r"""
    #include <variant>
    #include <string>
    #include <stdexcept>
    #include <cstdio>
    struct Thrower {
      Thrower() = default;
      Thrower(const Thrower &) { throw std::runtime_error("copy"); }
    };
    void p() {
      std::variant<std::string, Thrower> v;
      v = "str";
      printf("%d ", v.valueless_by_exception());
      try { v = Thrower(); } catch (const std::runtime_error &) {}
      printf("%d\n", v.valueless_by_exception());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "0 1\n"


def test_a_store_into_a_variant_fills_the_variant_the_name_already_is(capsys) -> None:
    """The name is not rebound to another object: a variant whose address was taken before
    the store is read through that address afterwards, as C++'s in-place ``operator=``
    means. The reference ``r`` below holds ``v`` itself, not a copy of it."""
    source = r"""
    #include <variant>
    #include <string>
    #include <cstdio>
    void p() {
      std::variant<int, std::string> v;
      std::variant<int, std::string> &r = v;
      v = 7;
      printf("%d %d\n", (int)r.index(), std::get<0>(r));
      v = std::string("text");
      printf("%d %s\n", (int)r.index(), std::get<1>(r).c_str());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "0 7\n1 text\n"


def test_one_variant_copied_into_another_keeps_the_alternative_it_holds(capsys) -> None:
    """``v = w``: the copy assignment takes ``w``'s alternative, and the value with it."""
    source = r"""
    #include <variant>
    #include <string>
    #include <cstdio>
    void p() {
      std::variant<int, std::string> w;
      w = std::string("kept");
      std::variant<int, std::string> v;
      v = w;
      printf("%d %s\n", (int)v.index(), std::get<1>(v).c_str());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 kept\n"


def test_a_file_spelling_an_eight_bit_alternative_is_the_class_the_program_holds() -> None:
    """A column of ``std::vector<char>`` and one of ``std::vector<std::int8_t>`` are one
    numpy ``int8`` here, so the class an element is built as is named for a ``char`` either
    way: the alternative a file normalises to ``std::int8_t`` is the ``std::vector<char>`` a
    macro holds, and a store of one into the other puts it in that alternative - which is
    what ``ntuple``'s ``CheckVariant`` writes and reads back."""
    from pycxx.std.containers import std
    from pycxx.std.references import assign_into
    from pycxx.std.stdlib import variant

    as_a_file_spells_it = variant["std::int32_t", "std::vector<std::int8_t>"]()
    held = std.vector["char"]()
    held.push_back("R")
    assign_into(as_a_file_spells_it, held)
    assert as_a_file_spells_it.index() == 1
    assert list(as_a_file_spells_it.held) == ["R"]
