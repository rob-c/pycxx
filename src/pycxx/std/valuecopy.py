"""C++ value construction preserves payloads while making independent object values."""

from __future__ import annotations

import copy
from collections.abc import Callable as Callable
from typing import Any as Any

import numpy as np


def value_copy(value: Any) -> Any:
    """``T b = a;`` for an object: a copy of it, not the same object under a second name."""
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    if isinstance(value, np.ndarray):
        return value.copy()
    copier = getattr(value, "__value_copy__", None)
    if copier is not None:
        return copier()
    try:
        return copy.deepcopy(value)
    except Exception:
        return copy.copy(value)


def copy_sharing(*names: str) -> Callable[[Any, dict[int, Any]], Any]:
    """The ``__deepcopy__`` of a class whose members ``names`` are pointers, references or
    shared pointers: a copy of an object holds what those point at, not copies of it.

    C++'s copy of a pointer is the address, so ``DataProduct b = a`` - or a vector of
    them copied - points where ``a`` does; every other member is copied as a value.
    """

    def __deepcopy__(self: Any, memo: dict[int, Any]) -> Any:
        kind: Any = type(self)
        made = kind.__new__(kind)
        memo[id(self)] = made
        for name, value in vars(self).items():
            setattr(made, name, value if name in names else copy.deepcopy(value, memo))
        return made

    return __deepcopy__

