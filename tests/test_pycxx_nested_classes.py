"""A member of a class declared inside another is laid out by its owner's own layout.

``Outer::Inner m_cache`` is how a macro spells a nested class's type, and ROOT's
``datamodelevolution`` declares exactly that - ``ClassAIns::Transient m_cache``. A nested class
is registered under its own name, because that is the Python class a translation writes, so a
qualified spelling used to find no class at all: the member had no size, and every class holding
one answered no offset - which is the map ``TDataMember::GetOffset`` and ``byte_offset`` read.

The expected numbers are what ROOT 6.40.04 printed for this source:
``In=16 Inner=1 Outer=24 Base=24 Derived=56``.
"""

from __future__ import annotations

from pycxx import run_source, translate

#: A nested class used both as a base's member and inside a polymorphic class, so that the
#: qualified spelling is the only thing standing between the member and its offset.
NESTED = r"""
#include <cstdio>
struct In { int a; double b; };
struct Outer {
   struct Inner { bool flag; };
   int    m_a;
   double m_b;
   Outer::Inner m_cache;
};
struct Base { virtual ~Base() {} int m_a; double m_b; };
struct Derived : Base { double m_c; Outer m_d; };
int nested() {
   printf("%zu %zu %zu %zu %zu\n", sizeof(In), sizeof(Outer::Inner), sizeof(Outer),
          sizeof(Base), sizeof(Derived));
   return 0;
}
"""


def test_a_nested_class_s_member_takes_the_room_its_owner_s_layout_gives_it(capsys) -> None:
    run_source(NESTED, "nested.C")
    assert capsys.readouterr().out == "16 1 24 24 56\n"


def test_the_offsets_of_a_class_holding_a_nested_class_are_the_itanium_ones() -> None:
    """``Outer`` is an ``int`` at 0, a ``double`` at 8 and the nested class at 16; ``Derived``
    puts its base's members at 8 and 16, then its own at 24 and a member of ``Outer`` at 32."""
    text = translate(NESTED, "nested.C")
    assert "_cxx_offsets_ = {'m_a': 0, 'm_b': 8, 'm_cache': 16}" in text
    assert "_cxx_offsets_ = {'m_a': 8, 'm_b': 16, 'm_c': 24, 'm_d': 32}" in text
