"""Pointers that walk along an array, compared by where they point and not by what is there.

What is expected here is what clang 17 prints of the same program compiled.
"""

from __future__ import annotations

import numpy as np
import pytest

from pycxx import run_source
from pycxx.std.buffers import CharBuffer, pointer_diff, pointer_moved, pointer_order, same_pointer

PROGRAM = r"""
#include <cstdio>
int total(const int *from, const int *to) {
   int sum = 0;
   for (; from != to; ++from) sum += *from;
   return sum;
}
void walks() {
   int a[4] = {3, 1, 4, 1};
   int *p;
   int sum = 0;
   for (p = a; p < a + 4; ++p) sum += *p;
   printf("%d %ld %d\n", sum, (long)(p - a), total(a + 1, p));
   for (int *q = a; q != a + 4; q++) *q *= 2;
   for (const int *q = a + 3; q >= a; --q) printf("%d ", *q);
   printf("\n");
   double d[3] = {0.5, 1.5, 2.5};
   double *e = d + 3, *b = d;
   while (b < e) printf("%g ", *b++);
   e -= 2;
   printf("%ld %g %g %d %d\n", (long)(e - d), *e, *(b - 1), b > e, b == d + 3);
   double *back = b--;
   printf("%g %d %d\n", *b, back <= b, d == e - 1);
   double *one = new double[2]{1, 1}, *other = new double[2]{1, 1};
   printf("%d %d\n", one == other, one != other);
   char s[] = "abc";
   for (char *c = s; *c; ++c) printf("%c.", *c);
   const char *word = "words", *rest = word + 2;
   printf("%d %d\n", word < rest, rest <= word);
}
"""


def test_a_pointer_is_compared_by_where_it_points(capsys: pytest.CaptureFixture[str]) -> None:
    run_source(PROGRAM, "walks.C")
    assert capsys.readouterr().out == (
        "9 4 6\n2 8 2 6 \n0.5 1.5 2.5 1 1.5 2.5 1 1\n2.5 0 1\n0 1\na.b.c.1 0\n"
    )


def test_a_pointer_past_either_end_keeps_its_place_and_comes_back() -> None:
    array = np.arange(4.0)
    end, before, beyond = (pointer_moved(array, by) for by in (4, -1, 9))
    assert [pointer_diff(one, array) for one in (end, before, beyond)] == [4, -1, 9]
    assert [len(one) for one in (end, before, beyond)] == [0, 0, 0]
    again = pointer_moved(pointer_moved(end, 1), -3)
    again[0] = 7.0
    assert (array[2], len(again), pointer_moved(before, 1).tolist()) == (7.0, 2, [0, 1, 7, 3])
    with pytest.raises(IndexError):
        end[0]


def test_a_pointer_moved_is_of_the_memory_it_was_in() -> None:
    letters = CharBuffer(3)
    assert isinstance(pointer_moved(pointer_moved(letters, 3), -3), CharBuffer)
    fixed = np.arange(3)
    fixed.flags.writeable = False
    assert not pointer_moved(fixed[1:], -1).flags.writeable
    assert pointer_moved("text", 2) == "xt"


def test_what_is_no_array_is_compared_as_it_compares_itself() -> None:
    assert pointer_order(2, 1) == 1 and pointer_order("b", "c") == -1
    array = np.zeros(2)
    assert not same_pointer(array, None) and not same_pointer(None, array)
    assert same_pointer(None, None) and same_pointer("a", "a") and not same_pointer(1, 2)
