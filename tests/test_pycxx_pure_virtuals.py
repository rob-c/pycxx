"""A class declares its pure virtual members so a caller can tell it is abstract.

The marker is emitted only on the class that declares one: a derived class that
overrides the member is concrete, and the reader follows the inheritance itself.
"""

from __future__ import annotations

from pycxx import translate


def test_a_pure_virtual_member_is_recorded_on_the_class_declaring_it() -> None:
    python = translate("""
class Shape {
public:
   virtual ~Shape() {}
   virtual int Area() const = 0;
};
class Square : public Shape {
public:
   int Area() const override { return 4; }
};
""")
    assert "_cxx_pure_ = ('Area',)" in python
    square = python.split("class Square", 1)[1]
    assert "_cxx_pure_" not in square


def test_a_deleted_or_defaulted_member_is_not_pure() -> None:
    python = translate("""
class Plain {
public:
   Plain() = default;
   Plain(const Plain &) = delete;
   virtual int Value() const { return 1; }
};
""")
    assert "_cxx_pure_" not in python
