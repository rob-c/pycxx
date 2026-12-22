"""A template argument's spelling: the enumeration's name, and the array's extent.

A library is given the type a program wrote, not the stand-in this kit holds it as: a
field of an enumeration is named by the enumeration and not by the integer under it, and
an array is a type of its own - ``float[2]`` is a ``std::array`` - not its element's.
"""

from __future__ import annotations

import re
from dataclasses import replace

from pycxx import translate
from pycxx.ctype import CType
from pycxx.dialect import Dialect
from pycxx.emit_names import type_text

#: A library that makes fields, as ROOT's ``RFieldBase`` and ``RNTupleModel`` do.
MAKING = replace(Dialect(), field_makers=frozenset({"MakeField"}))


def test_an_enumeration_is_spelled_by_its_own_name() -> None:
    """``MakeField<E>`` hands the library ``E``: given ``int`` it cannot tell the
    enumeration from the plain number, and a field of one is named by the enumeration."""
    python = translate(
        """
        enum E { kA = 1 };
        void p() { MakeField<E>("e"); }
        """,
        "p.C",
        MAKING,
    )
    assert "MakeField['E']" in python


def test_an_array_is_spelled_with_its_extent() -> None:
    """``MakeField<float[2]>`` hands the library ``float[2]``: a field of the element type
    is not the field of the array, whose extent is part of its type."""
    python = translate(
        """
        void p() { MakeField<float[2]>("a"); MakeField<int[2][3]>("b"); }
        """,
        "p.C",
        MAKING,
    )
    assert "MakeField['float[2]']" in python
    assert "MakeField['int[2][3]']" in python


def test_an_enumeration_inside_a_container_keeps_its_name() -> None:
    """The name reaches into a template's arguments: ``std::vector<E>`` is a vector of the
    enumeration, not a vector of the integers it is stored as."""
    python = translate(
        """
        enum E { kA = 1 };
        void p() { MakeField<std::vector<E>>("v"); }
        """,
        "p.C",
        MAKING,
    )
    assert "MakeField['std::vector<E>']" in python


def test_a_type_text_keeps_the_pointer_stars_after_the_array_extent() -> None:
    """``int[2] *`` is a pointer to the array: the extent binds tighter than the star."""
    assert type_text(CType("int", dims=[2], pointer=1)) == "int[2]*"
    assert type_text(CType("int", enum="E")) == "E"


#: A library whose class no macro declares, as ROOT's ``RNTupleModel`` is, with the field
#: maker a program writes a field's value through.
LIBRARY = Dialect(
    name="lib",
    translator="lib-translator",
    class_pattern=re.compile(r"^Lib[A-Z]\w*$"),
    type_namespaces=frozenset({"Lib"}),
    host="LIB",
    host_namespace="Lib",
    runtime="lib_runtime",
    runtime_names=frozenset(),
    field_makers=frozenset({"MakeField"}),
)


def test_a_fields_get_designates_the_object_the_entry_holds() -> None:
    """``new (field.get()) T(...)`` writes into the object the entry holds: a dialect's
    field maker hands back that object here, so the pointer's ``get()`` is the object
    itself and not a call of it."""
    python = translate(
        """
        struct Point { int x; };
        void p(LibModel &m) { auto f = m->MakeField<Point>("p"); new (f.get()) Point{1}; }
        """,
        "p.C",
        LIBRARY,
    )
    assert "construct_into(f, Point(1))" in python


#: A library whose template a program instantiates with the standard's own names.
INSTANTIATING = replace(LIBRARY, templates=frozenset({"MakeUninitArray"}))


def test_a_std_name_of_one_word_is_still_a_type_argument() -> None:
    """``MakeUninitArray<std::byte>`` is a template-id, not a comparison: ``std::byte`` is
    an enumeration of the standard's and a type like any other it names."""
    python = translate(
        """
        void p(LibModel &m) { m->MakeUninitArray<std::byte>(4); }
        """,
        "p.C",
        INSTANTIATING,
    )
    assert "MakeUninitArray['std::byte'](4)" in python
