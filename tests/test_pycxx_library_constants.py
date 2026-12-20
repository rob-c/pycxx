"""A constant the library's headers define, in a program that never declares it: the dialect
says what number it is.

A macro includes a library's header with an angle bracket - ``#include
<ROOT/RNTupleTypes.hxx>`` - and the translator reads the quoted includes it finds and no
others, so an enumeration the header defines is a name the program never declares. Where
C++ needs that name as a number - a class template's value parameter, and the specialisation
keyed by it, as ROOT's ``RColumnElement<bool, ENTupleColumnType::kUnknown>`` - the
specialisation is one "for arguments this translator cannot work out" unless the number is
known, and the translator cannot know a library's numbers: its dialect can.
"""

from __future__ import annotations

import re
import types

from pycxx import Refusal, run_source, translate
from pycxx.dialect import Dialect

#: The library's enumeration, as the headers a program does not read define it.
LIBRARY = types.SimpleNamespace(
    ENTupleColumnType=types.SimpleNamespace(kUnknown=0, kReal32=8),
    ECollectionType=types.SimpleNamespace(kSTLvector=1),
)


def _constant(name: str) -> int | None:
    """The library's enumerators, by the names C++ spells them: ``Kind::kUnknown`` is
    looked up on the library's own ``Kind``."""
    parts = name.split("::")
    owner = getattr(LIBRARY, parts[-2], None) if len(parts) > 1 else None
    value = getattr(owner, parts[-1], None) if owner is not None else None
    return value if isinstance(value, int) else None


#: A library whose enumeration a program's headers define and the program never declares.
LIB = Dialect(
    name="lib",
    translator="lib-translator",
    class_pattern=re.compile(r"^Lib[A-Z]\w*$"),
    host="LIB",
    runtime="lib_runtime",
    runtime_names=frozenset(),
    library_constant=_constant,
)


def test_a_specialisation_keyed_by_the_librarys_constant_is_the_number_it_stands_for() -> None:
    """``LibBox<bool, Kind::kUnknown>`` is the class a specialisation for that number is, and
    an instance with the parameter defaulted to it is that class - so the specialisation's
    body is what the instance answers."""
    made = translate(
        """
        template <typename T, ENTupleColumnType K = ENTupleColumnType::kUnknown> class LibBox {
           public: int which() { return 1; } };
        template <> class LibBox<bool, ENTupleColumnType::kUnknown> {
           public: int which() { return 7; } };
        int p() { LibBox<bool> b; LibBox<int> i; return 10 * b.which() + i.which(); }
        """,
        dialect=LIB,
    )
    assert "class LibBox__bool_0" in made
    assert "LibBox__bool_0()" in made
    assert "LibBox__int_0()" in made


def test_the_librarys_constant_is_asked_the_name_cpp_spells() -> None:
    """``ENTupleColumnType::kUnknown`` is asked as written, qualifier and item, so a dialect
    that knows the enumeration under its own namespace answers its item."""
    asked: list[str] = []

    def recorded(name: str) -> int | None:
        asked.append(name)
        return _constant(name)

    dialect = Dialect(**{**{field: getattr(LIB, field) for field in LIB.__dataclass_fields__},
                         "library_constant": recorded})
    made = translate(
        """
        template <typename T, int K = ENTupleColumnType::kUnknown> class LibBox {
           public: int which() { return K; } };
        int p() { LibBox<int> i; return i.which(); }
        """,
        dialect=dialect,
    )
    assert "ENTupleColumnType::kUnknown" in asked
    assert "class LibBox__int_0" in made


def test_a_library_with_no_such_constant_is_refused_as_before() -> None:
    """A dialect that answers nothing leaves the specialisation one for arguments the
    translator cannot work out, which is the refusal it was."""
    plain = Dialect(**{**{field: getattr(LIB, field) for field in LIB.__dataclass_fields__},
                       "library_constant": None})
    try:
        translate(
            """
            template <typename T, int K = ENTupleColumnType::kUnknown> class LibBox {
               public: int which() { return K; } };
            template <> class LibBox<bool, ENTupleColumnType::kUnknown> {
               public: int which() { return 7; } };
            """,
            dialect=plain,
        )
    except Refusal as refusal:
        assert "cannot work out" in str(refusal)
    else:
        raise AssertionError("a constant no dialect answers was worked out")


def test_a_constexpr_local_is_the_number_a_template_argument_needs(capsys) -> None:
    """``constexpr int kN = 4; f(std::make_integer_sequence<int, kN>{})``: C++ needs a
    *number* where a template's value argument is written, and a ``constexpr`` of the
    function's own is one - no header declares it, so only the declaration says what it is.
    Apple clang's run of this program prints 4, 46, 3."""
    run_source(
        """
        #include <array>
        #include <cstdio>
        #include <utility>

        template <int... N>
        static void summed(int first, std::integer_sequence<int, N...>)
        {
            printf("%d\\n", (0 + ... + (N + first)));
        }

        void constant_locals()
        {
            constexpr auto kN = 4;
            std::array<int, kN> held{};
            printf("%d\\n", (int)held.size());
            summed(10, std::make_integer_sequence<int, kN>{});
            constexpr int kM = 3;
            summed(0, std::make_integer_sequence<int, kM>{});
        }
        """,
        "constant_locals.C",
    )
    assert capsys.readouterr().out.split() == ["4", "46", "3"]


def test_a_const_that_is_no_constant_name_is_not_folded() -> None:
    """A ``const`` given a call's answer names no number: folding it would need the answer
    before the call runs, so the template's argument is left to the run, which cannot make
    it. A ``constexpr`` local of the same shape is the number it was given."""
    from pycxx.translation import translation

    python = translation(
        """
        #include <cstdlib>
        #include <utility>

        template <int... N>
        static void counted(std::integer_sequence<int, N...>) {}

        void constant_unknown()
        {
            const int n = std::rand();
            counted(std::make_integer_sequence<int, n>{});
        }

        constexpr int three() { return 3; }

        void constant_known()
        {
            constexpr int n = 2 + 1;
            counted(std::make_integer_sequence<int, n>{});
        }
        """,
        "not_a_constant.C",
    ).python
    assert "make_integer_sequence['int', n]()" in python, \
        "the count no declaration fixes keeps the call for the run"
    assert "counted__0_1_2((0, 1, 2))" in python, "the constexpr count names the instance"
