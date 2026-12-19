"""``offsetof(T, member)``: the member's byte offset, which C++ works out when it compiles.

Its second argument is a *member designator* - a name, never evaluated - so a translation
that reads it as a value asks for ``MyStruct.myShort``, which is no value at all. The layout
the translator already works out for the class's ``_cxx_offsets_`` is the same table
``TDataMember::GetOffset`` answers from, so the number is the one a dictionary gives.
"""

from __future__ import annotations

from pycxx import run_source


def test_offsetof_is_the_offset_the_layout_puts_the_member_at(capsys) -> None:
    """``offsetof(MyStruct, myFloat)`` is 4 - a ``short`` at the start, the ``float`` at the
    next four-byte boundary - which is what ``ntuple_show`` compares a record field's own
    ``GetOffsets()`` against."""
    source = r"""
    #include <cstddef>
    #include <cstdio>
    struct MyStruct { short myShort; float myFloat; };
    void p() {
      printf("%lu %lu\n", (unsigned long)offsetof(MyStruct, myShort),
             (unsigned long)offsetof(MyStruct, myFloat));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "0 4\n"


def test_offsetof_of_a_member_a_base_declares_is_its_offset_in_this_class(capsys) -> None:
    """A base's members sit where the base sits, which is where a store through the derived
    object's own member offset finds them."""
    source = r"""
    #include <cstddef>
    #include <cstdio>
    struct Base { int first; };
    struct Derived : Base { double second; };
    void p() {
      printf("%lu\n", (unsigned long)offsetof(Derived, first));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "0\n"
