"""Placement new of an array writes the whole array where the pointer designates.

``new (where) T[n]{a, b}`` is how a framework fills the memory it owns - an
``RNTuple`` field's array, a field object built through ``ConstructValue``. The
grammar keeps the count and the values (:mod:`test_pycxx_placement_new`); what is
written is every element, from the first one the pointer designates, which a single
``construct_into`` of the first value alone gets wrong.
"""

from __future__ import annotations

import numpy as np

from pycxx import run_source, translate


def test_every_value_written_is_in_the_memory_the_pointer_designates(capsys) -> None:
    """``new (arr) float[2]{1.5f, 2.5f}`` puts both values in ``arr``, and leaves the rest
    of the array as it was: C++ writes the two elements the count names."""
    source = r"""
    #include <cstdio>
    #include <new>
    void p() {
      float *arr = new float[4]{9, 9, 9, 9};
      new (arr) float[2]{1.5f, 2.5f};
      printf("%.1f %.1f %.1f\n", arr[0], arr[1], arr[2]);
      delete[] arr;
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1.5 2.5 9.0\n"


def test_the_whole_array_is_built_not_just_its_first_value() -> None:
    """The new-expression is the array's every value, so what is stored through the pointer
    is that array rather than the ``f32(1.5)`` a store of the first item alone would give."""
    python = translate("""
    void f(float *where) { new (where) float[2]{1.5f, 2.5f}; }
    """, "f.C")
    assert "construct_array_into(where, array('float', 2, [f32(1.5), f32(2.5)]))" in python


def test_an_array_of_arrays_is_written_row_by_row(capsys) -> None:
    """``new (where) float[2][2]{{1, 2}, {3, 4}}``: both rows, at the widths the type has."""
    source = r"""
    #include <cstdio>
    #include <new>
    void p() {
      float *rows = new float[4]{9, 9, 9, 9};
      new (rows) float[2][2]{{1, 2}, {3, 4}};
      printf("%.1f %.1f %.1f %.1f\n", rows[0], rows[1], rows[2], rows[3]);
      delete[] rows;
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1.0 2.0 3.0 4.0\n"


def test_an_array_put_in_a_slot_of_an_array_of_arrays_is_the_slot_s_value(capsys) -> None:
    """``new (clones[i]) T(...)`` writes slot ``i``: an array written there takes the slot's
    whole value, as a store of the array itself is."""
    source = r"""
    #include <cstdio>
    #include <new>
    void p() {
      float *slots[2] = {new float[2]{9, 9}, new float[2]{8, 8}};
      new (slots[1]) float[2]{1.5f, 2.5f};
      printf("%.1f %.1f\n", slots[1][0], slots[1][1]);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1.5 2.5\n"


def test_the_memory_a_cell_designates_takes_every_value_too() -> None:
    """A pointer kept as a cell - the memory a field object hands over - designates the
    array the cell holds, and every value goes in there."""
    from pycxx.runtime.objects import construct_array_into
    from pycxx.std.cells import Cell

    cell = Cell(np.zeros(3, dtype=np.float32), "float")
    construct_array_into(cell, np.array([1.5, 2.5], dtype=np.float32))
    assert list(cell.value) == [1.5, 2.5, 0.0]  # the third element left as it was
