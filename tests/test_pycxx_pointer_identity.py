"""Two pointers are compared by address, not by the values they point at.

C++'s ``p != q`` asks whether two pointers name the same address, which two views of one
buffer do and two arrays of equal values do not. Python's ``!=`` of two NumPy views answers
element by element, and its truth is then ambiguous - so a program that compares the
pointers two containers' ``data()`` give has to be written as the address comparison C++
makes, which is what ``same_address`` is.
"""

from __future__ import annotations

import numpy as np

from pycxx import run_source, translate
from pycxx.std.cells import address_at, address_order, same_address

#: What clang 17 prints of the same program, which is a container's data pointer against
#: another's and against its own.
PROGRAM = r"""
#include <cstdio>
#include <vector>
void f(std::vector<float> &a, std::vector<float> &b) {
   printf("%d %d\n", (int)(a.data() != b.data()), (int)(a.data() == a.data()));
}
void p() { std::vector<float> a(2, 1.0f), b(2, 1.0f); f(a, b); }
"""


def test_two_containers_data_pointers_differ_and_one_is_itself(capsys) -> None:
    """``a.data() != b.data()`` is true of two vectors holding equal values, and
    ``a.data() == a.data()`` is true of one - the address, not the elements."""
    python = translate(PROGRAM, "p.C")
    assert "not same_address(a.data(), b.data())" in python
    run_source(PROGRAM, "p.C")
    assert capsys.readouterr().out == "1 1\n"


def test_two_views_of_one_buffer_share_an_address_and_two_arrays_do_not() -> None:
    """The address is the buffer's first element, so a view from an offset is the later
    address C++ computes and a second array of the same values is another address."""
    held = np.zeros(4, dtype=np.float32)
    assert address_at(held) != 0
    assert same_address(held, held[1:]) is False
    assert same_address(held, np.zeros(4, dtype=np.float32)) is False
    assert same_address(held, held) is True
    assert address_at(None) == 0
    assert same_address(None, None) is True


def test_an_object_compared_with_itself_is_its_own_address() -> None:
    """A pointer the kit keeps as the object it holds - no array of its own - is compared by
    the object's address, which is what ``this != &other`` asks of two of them."""
    class Marker:
        pass

    one, other = Marker(), Marker()
    assert same_address(one, one) is True
    assert same_address(one, other) is False
    assert same_address(one, None) is False
    assert address_order(one, one) == 0
    assert address_order(one, other) == -address_order(other, one)


#: What clang 17 prints of this program: the object's address, then the member the pointer
#: the address was made back into names. Written by a program that hands an address out as
#: text - as ``std::stringstream sstr; sstr << &reader;`` does in ROOT's own gtest
#: ``branchobject`` - for a line an interpreter is asked to run.
PRINTED_ADDRESS = r"""
#include <cstdio>
#include <sstream>
struct Thing { int x = 3; };
void show() {
   Thing t;
   std::stringstream sstr;
   sstr << &t;
   printf("%s\n", sstr.str().c_str());
}
"""


def test_an_address_a_stream_wrote_is_the_object_cast_back_from_its_number(capsys) -> None:
    """``(Thing *)n`` of the number ``os << &t`` wrote is the object *t* was: the address a
    stream prints is the one :func:`pointer_at` finds the object under, so a program may write
    an address into a line of C++ and have the interpreter make the very object of it."""
    run_source(PRINTED_ADDRESS, "show.C")
    address = int(capsys.readouterr().out.strip(), 16)
    run_source('void read(Thing *p) { printf("%d\\n", p->x); }', "read.C", call=False)
    run_source(f'void go() {{ Thing *p = (Thing *){address}; printf("%d\\n", p->x); }}',
               "go.C")
    assert capsys.readouterr().out == "3\n"


def test_a_pointer_member_is_stepped_where_it_is_as_an_expression(capsys) -> None:
    """``return _iter->ptr++;`` of an iterator's own data - C++'s ``Func_Next`` of a
    collection proxy walks the characters that way - is a step of the view the member
    holds, the one before it given back. A step of a name was written out; a member's was
    refused, so a proxy's ``Func_Next`` could not be translated at all.
    """
    source = r"""
    #include <cstdio>
    struct IteratorData { char *ptr; };
    int steps() {
       char buf[] = "abc";
       IteratorData it{buf};
       char *first = it.ptr++;
       char *second = it.ptr++;
       printf("%s %s\n", first, second);
       return (int)*second;
    }
    """
    run_source(source, "steps.cxx")
    assert capsys.readouterr().out == "abc bc\n"


def test_two_pointers_to_objects_are_ordered_by_address(capsys) -> None:
    """``this < &c``: two pointers to objects, which C++ compares by address. Left to
    Python's ``<`` it called the class's own ``operator<`` again, endlessly."""
    source = r"""
    struct Hit {
       int a;
       bool operator<(const Hit &c) const { return this < &c; }
    };
    void f() {
       Hit a, b;
       Hit *p = &a, *q = &b;
       printf("%d %d %d %d\n", (int)(a < b), (int)(b < a), (int)(p < q), (int)(p > q));
    }
    """
    python = translate(source, "f.cxx")
    assert "address_order(self, c) < 0" in python
    run_source(source, "f.cxx")
    out = capsys.readouterr().out
    assert out in ("1 0 1 0\n", "0 1 0 1\n")
