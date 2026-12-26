"""``std::span``: a window onto elements someone else owns.

C++'s ``std::span<T>`` is a pointer and a length, and it copies nothing: a
function handed a span writes the caller's own elements. Python cannot hand
out the address of a local ``double``, so what a translated ``&x`` gives is a
:class:`~xrdroot.cppstd.cells.Cell`, and what ``&v[i]`` gives is an
``ItemRef``; both answer ``x[0]`` for reading and for writing. A span
therefore holds *the thing that can be indexed* - a cell, or the sequence
itself (a ``std::vector``, a NumPy array, a list) - and indexes that, which is
how ``result[i] = ...`` inside a function reaches the caller's variable.

The element type is not kept. ``std::span<const double>`` and
``std::span<double>`` are one class here, because the whole of what a span
does - index what it was given - does not depend on it; a program that wrote
through a ``const`` span would not have compiled in C++ either.
"""

from __future__ import annotations

from collections.abc import Iterator as Iterator
from typing import Any as Any

from .cells import ItemRef

__all__ = ["span"]


def _is_count(count: Any) -> bool:
    """Is ``count`` a number of elements rather than the end pointer of C++'s two-pointer
    constructor?

    A number of any spelling a macro gave it - an ``int``, a ``float`` or a NumPy integer -
    counts elements; an ``ItemRef`` (``&(v[0]) + i``) is a pointer even though it answers
    ``__index__`` as the element it points at, and a moved array view is a tail to measure.
    """
    return not isinstance(count, ItemRef) and (
        isinstance(count, (int, float)) or hasattr(count, "__index__")
    )


def _distance(first: Any, last: Any) -> int:
    """How many elements the two-pointer constructor ``span(first, last)`` spans.

    Two ``ItemRef``s into one container - what ``&(v[0]) + i`` gives for a ``std::vector`` -
    differ by their keys; two tails of one array view differ by their lengths.
    """
    if isinstance(first, ItemRef) and isinstance(last, ItemRef):
        return int(last.key) - int(first.key)
    return len(first) - len(last)


class span:
    """``count`` elements starting at what ``data`` indexes; all of it if ``count`` is absent.

    A ``count`` that is a pointer rather than a number is the second of C++'s two-pointer
    constructor - ``span(first, last)`` - so the span runs from ``data`` up to it.

    ``std::span<double> s;`` is a legal C++ declaration of an empty span, so a
    span made from nothing is empty rather than an error.
    """

    __slots__ = ("_data", "_size")

    def __init__(self, data: Any = None, count: Any = None) -> None:
        self._data = [] if data is None else data
        if count is None:
            self._size = len(self._data)
        elif _is_count(count):
            self._size = int(count)
        else:
            self._size = _distance(self._data, count)

    @classmethod
    def __class_getitem__(cls, element: Any) -> type[span]:
        """``std::span<float>``: this class, whatever it is a span of."""
        return cls

    def size(self) -> int:
        return self._size

    def empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> Any:
        return self._data[index]

    def __setitem__(self, index: int, value: Any) -> None:
        self._data[index] = value

    def __iter__(self) -> Iterator[Any]:
        for index in range(self._size):
            yield self._data[index]

    def __repr__(self) -> str:
        return f"span({self._size} elements)"
