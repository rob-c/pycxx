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
from pycxx.std.cells import address_at, same_address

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
