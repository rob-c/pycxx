"""Placement new of an array: the memory given to it holds the array's values.

``new (where) T[n]{a, b}`` builds a whole array of ``T`` in memory a framework handed
over - an ``RNTuple``'s field, whose array the writer fills rather than the translation.
The grammar keeps what C++ wrote: the count, the values and the place, so that it reads
as ``new T[n]{a, b}`` does, less the allocation.
"""

from __future__ import annotations

import numpy as np

from pycxx.dialect import Dialect, using
from pycxx.nodes import ExprStmt, Function, New
from pycxx.parse_decl import parse
from pycxx.preprocessor import preprocess


def _new(source: str) -> New:
    """The new-expression the one statement of ``f()`` in ``source`` is."""
    tokens, _ = preprocess(source, "<placement>", None)
    with using(Dialect()):
        found = parse(tokens)
    function = next(decl for decl in found.decls if isinstance(decl, Function))
    assert function.body is not None
    statement = function.body.body[0]
    assert isinstance(statement, ExprStmt)
    assert isinstance(statement.expr, New)
    return statement.expr


def test_a_placement_new_of_an_array_keeps_its_count_its_values_and_where_it_goes() -> None:
    found = _new("void f(float *where) { new (where) float[2]{1.5f, 2.5f}; }")
    assert found.ctype.name == "float"
    assert found.ctype.dims == []
    assert found.count is not None
    assert found.count.value == 2  # the count is the array's first dimension, as `new`'s is
    assert found.braces
    assert [item.value for item in found.args or []] == [1.5, 2.5]
    assert found.place is not None


def test_a_placement_new_of_an_array_of_arrays_keeps_the_rows_its_type_is() -> None:
    found = _new("void f(float (*where)[2]) { new (where) float[2][2]{{1, 2}, {3, 4}}; }")
    assert found.ctype.name == "float"
    assert [dim.value for dim in found.ctype.dims] == [2]
    assert found.count is not None
    assert found.count.value == 2
    assert found.braces


def test_a_placement_new_of_an_object_reads_as_it_did_before() -> None:
    found = _new("struct P { int x; }; void f(P *where) { new (where) P(); }")
    assert found.ctype.name == "P"
    assert found.count is None
    assert not found.braces
    assert found.args == []
    assert found.place is not None


def test_a_placement_new_of_an_array_writes_the_items_of_a_librarys_own_array() -> None:
    """A field's entry holds its ``std::array``, and the placement new writes into that
    array rather than into a copy of it: the library's array keeps its items where they
    are, so each item is given the value it takes."""
    from pycxx.runtime.objects import construct_array_into
    from pycxx.std.containers import std

    held = std.array["uint8_t", 4]()
    construct_array_into(held, np.asarray([0, 1, 2, 3], np.uint8))
    assert list(held) == [0, 1, 2, 3]
