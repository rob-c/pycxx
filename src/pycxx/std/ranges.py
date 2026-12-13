"""Ranges of numbers copied, combined and filled all at once, where one by one gives the same.

``std::transform`` goes from element to element. Over memory that NumPy can see - an array, a
``std::vector`` of numbers - the whole range at once is the same thing, as long as no element is
written before a later one is read from its place.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["combined_at_once", "copied_at_once", "filled_at_once", "moved_at_once"]

#: What each comparison is of an array.
_COMPARED = {"<": np.less, ">": np.greater, "<=": np.less_equal, ">=": np.greater_equal}


def _memory(held: Any) -> Any:
    """The numbers of an array or a vector where they are kept, or ``None`` of anything else."""
    if not isinstance(held, np.ndarray) and not hasattr(held, "__array_interface__"):
        return None
    found = np.asarray(held)
    return found if found.ndim == 1 and found.dtype.kind in "biuf" else None


def _part(held: Any, start: int, count: int) -> Any:
    """``count`` numbers from ``start`` on, or ``None`` if there are not so many."""
    if held is None or start < 0 or len(held) < start + count:
        return None
    return held[start : start + count]


def copied_at_once(source: Any, start: int, stop: Any, target: Any, at: int) -> bool:
    """Copy a range of numbers, if both its ends are in memory of one type; whether it was.

    A range may be copied onto a later part of itself: ``std::copy`` of plain numbers moves the
    memory as it was, and so does this.
    """
    read = _memory(source)
    if read is None:
        return False
    read = read[start:stop]
    write = _part(_memory(target), at, len(read))
    if write is None or write.dtype != read.dtype:
        return False
    write[:] = read
    return True


def combined_at_once(
    ranges: tuple[tuple[Any, int], ...], count: int, function: Any, dtype: Any
) -> bool:
    """Store ``function`` of two ranges in a third, each a container and where it begins there.

    Either may be written over itself, as ``a = a + b`` is, but not over a shifted part, whose
    later elements are to be read after they are written.
    """
    first, second, write = (_part(_memory(held), at, count) for held, at in ranges)
    if any(one is None or one.dtype != dtype for one in (first, second, write)):
        return False
    if _shifted(first, write) or _shifted(second, write):
        return False
    function(first, second, out=write)
    return True


def moved_at_once(
    turns: range, target: Any, at: Any, source: Any, begin: Any, *choice: Any
) -> bool:
    """``target[at + i] = source[begin + i]`` for every ``i`` of ``turns``; whether it was done.

    ``choice`` is a comparison, a number and another: where the comparison of what is read with
    the first does not hold, the second is stored. The comparison is made in double precision,
    as C++ makes that of a ``float`` with a number of either kind.
    """
    write = _part(_memory(target), int(at) + turns.start, len(turns))
    read = _part(_memory(source), int(begin) + turns.start, len(turns))
    if write is None or read is None or write.dtype != read.dtype or write.dtype.kind != "f":
        return False
    if _shifted(read, write):
        return False
    if choice:
        test, limit, other = choice
        held = _COMPARED[test](read.astype(np.float64), limit)
        read = np.where(held, read, write.dtype.type(other))
    write[:] = read
    return True


def filled_at_once(target: Any, start: int, stop: int, value: Any) -> bool:
    """Store one number all over a range of floating-point numbers; whether it was done."""
    write = _memory(target)
    if write is None or write.dtype.kind != "f" or not isinstance(value, (int, float, np.number)):
        return False
    write[start:stop] = value
    return True


def _shifted(read: Any, write: Any) -> bool:
    here, there = (one.__array_interface__["data"][0] for one in (read, write))
    return here != there and bool(np.may_share_memory(read, write))
