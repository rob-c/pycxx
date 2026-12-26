"""Vectors a dialect knows: in-place swaps, alias spellings and element-wise maths returns."""

from __future__ import annotations

from dataclasses import replace

from pycxx import CXX, run_source, translate, using
from pycxx.ctype import CType
from pycxx.emit_templates import _conversion, _same_exact_type, _vector_family

#: A library's vector with a short name for one element type, as ROOT's ``RVec`` has.
LAB = replace(CXX, vector="LabVec", vector_aliases={"LabVecD": "double"},
              vector_namespaces=frozenset({"Lab"}))

SWAP = r"""
void use() {
   LabVec<double> a;
   LabVec<double> b;
   std::swap(a, b);
}
"""


def test_std_swap_of_a_dialect_container_uses_the_containers_own_swap() -> None:
    """C++'s ``std::swap`` on a container with its own ``swap`` changes the buffers in place;
    a dialect says which method stands for that exchange."""
    in_place = replace(CXX, containers=frozenset({"LabVec"}))
    assert "a.swap(b)" in translate(SWAP, "swap.C", in_place)
    custom = replace(in_place, vector_swap="std_swap")
    assert "a.std_swap(b)" in translate(SWAP, "swap.C", custom)
    assert "a, b = b, a" in translate(SWAP, "swap.C", CXX)


def test_a_vector_alias_and_its_template_spelling_are_one_type() -> None:
    """``LabVecD`` and ``LabVec<double>`` name one C++ type, so overload ranking treats them
    alike; a std::vector or a foreign namespace is not the dialect's vector."""
    alias = CType("Lab::LabVecD")
    templated = CType("Lab::LabVec", args=[CType("double")])
    with using(LAB):
        assert _vector_family(alias) == ("LabVec", "double")
        assert _vector_family(templated) == ("LabVec", "double")
        assert _same_exact_type(alias, templated)
        assert _same_exact_type(templated, alias)
        assert _conversion(alias, templated) == 0
        assert not _same_exact_type(alias, CType("Lab::LabVec", args=[CType("float")]))
        assert not _same_exact_type(CType("Lab::LabVecD", pointer=1), alias)
        assert not _same_exact_type(CType("Lab::LabVecD", dims=[2]), alias)
        assert _vector_family(CType("std::vector", args=[CType("double")])) is None
        assert _vector_family(CType("Other::LabVecD")) is None
        assert _vector_family(CType("Lab::LabVec")) is None
        assert _vector_family(CType("Lab::LabVec", args=["double"])) is None
        assert _vector_family(CType("Plain")) is None


def test_a_string_parameter_ranks_against_a_string_argument_as_a_conversion() -> None:
    """A ``std::string_view`` parameter and a C string argument are both text to the runtime,
    and C++ ranks that conversion so an ordinary overload can still win a tie over a
    template."""
    with using(CXX):
        assert _conversion(CType("std::string_view"), CType("char", pointer=1)) == 1
        assert _conversion(CType("std::string"), CType("std::string_view")) == 1
        assert _conversion(CType("std::string"), CType("std::string")) == 0


def test_an_ordinary_defaulted_string_overload_beats_the_template() -> None:
    """ROOT's ``CheckEqual(RVecD, RVecD, std::string_view msg = "")`` takes two or three
    arguments; the defaulted parameter must not disqualify it, and the string argument's
    rank must not erase it, or the template beside it would take the call."""
    source = r"""
#include <string_view>
int CheckEqual(double a, double b, std::string_view msg = "") { return 2; }
template <typename T, typename V>
int CheckEqual(T a, V b, std::string_view msg = "") { return 1; }
int prog() {
   return 10 * CheckEqual(1.0, 2.0, "msg") + CheckEqual(1.0, 2.0);
}
"""
    assert run_source(source, "prog.C") == 22
    python = translate(source, "prog.C")
    assert "CheckEqual__1(1.0, 2.0, 'msg')" in python
    assert "CheckEqual__1(1.0, 2.0)" in python


def test_a_maths_call_on_an_elementwise_vector_returns_that_vector() -> None:
    """``sqrt(v)`` of a dialect vector is an element-wise result, so overload resolution sees
    the vector type; a scalar call still returns the scalar the maths function gives."""
    source = r"""
#include <cmath>
template <typename T> struct LabVec { T x; };
int Take(LabVec<double> a) { return 2; }
template <typename T> int Take(T a) { return 1; }
int prog() {
   LabVec<double> v{0.0};
   return 10 * Take(sqrt(v)) + Take(sqrt(4.0));
}
"""
    python = translate(source, "prog.C", replace(CXX, vector="LabVec"))
    assert "Take__1(sqrt(v))" in python
    assert "Take__double(sqrt(4.0))" in python
