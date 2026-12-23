"""C++ reference stores and copy-assignment preserve their destination lvalues.

Containers register their native layouts explicitly. Generic assignment can
then preserve vector storage without importing or discovering an adapter.
User assignment hooks keep their original priority and return contracts.
"""

from __future__ import annotations

import copy
from collections.abc import Callable as Callable
from typing import Any as Any

import numpy as np

from .valuecopy import value_copy as value_copy
from .vectorassign import assigned as _assigned_vector

__all__ = ["assign_call", "assign_into", "store_through", "assign_vector", "Tie", "tie",
           "IGNORE",
           "store_reference", "increment_reference", "forward_as_tuple"]


def store_reference(
    value: Any, reference: Any, conversion: Callable[[Any, Any], Any], compound: bool = False,
) -> Any:
    # RHS is evaluated before the destination; compound stores read that destination once.
    reference.value = conversion(reference.value if compound else None, value)
    return reference


def increment_reference(reference: Any, delta: int) -> Any:
    # Prefix increment is an lvalue; the typed branch address narrows the stored result.
    reference.value = reference.value + delta
    return reference


def assign_call(obj: Any, args: tuple[Any, ...], value: Any) -> Any:
    """``obj(*args) = value``, through ``__setcall__`` or ``__setitem__``."""
    setcall = getattr(obj, "__setcall__", None)
    if callable(setcall):
        setcall(*args, value)
        return value
    if hasattr(obj, "__setitem__"):
        obj[args[0] if len(args) == 1 else args] = value
        return value
    raise TypeError(
        f"{type(obj).__name__} has neither __setcall__ nor __setitem__, so what its "
        "operator() returns cannot be assigned to"
    )


def store_through(pointer: Any, value: Any) -> Any:
    """``*p = value``: into the cell (or array) ``p`` is, or the object it points at."""
    from .containers import _ObjectVector

    # A cell's value is data; an object whose ``value`` is a method is no cell.
    held = getattr(pointer, "value", assign_into)
    if not callable(held) and not hasattr(pointer, "_assign"):
        pointer.value = value
        return value
    if isinstance(pointer, (np.ndarray, list)):
        pointer[0] = value
        return value
    # A pointer store identifies the existing container. The generic whole-vector
    # operator only accepts registered numeric layouts and must not probe callbacks.
    if (issubclass(type(pointer), _ObjectVector) and issubclass(type(value), _ObjectVector)
            and not hasattr(type(pointer), "_assign")):
        pointer.assign(value)
        return pointer
    return assign_into(pointer, value)


class Tie:
    """``std::tie(a, b)``: the names on one side of an assignment, as tuple unpacking is.

    C++ lets a tuple of references be assigned: ``std::tie(a, b) = pair`` copies into ``a`` and
    ``b``. The translation keeps the call - ``assign_call(std.tie, (a, b), value)`` - so the
    distribution happens here, through :func:`assign_into`, which copies a container *into* the
    object it is given rather than rebinding a name Python cannot rebind.
    """

    __slots__ = ()

    def __setcall__(self, *given: Any) -> Any:
        """``std::tie(...) = value``: each target takes its part, in order."""
        *targets, value = given
        parts = list(value)
        if len(parts) != len(targets):
            raise ValueError(
                f"std::tie names {len(targets)} targets and the right-hand side gave "
                f"{len(parts)} values; C++ needs one for each"
            )
        for target, part in zip(targets, parts, strict=True):
            # std::ignore takes its part and keeps nothing; a cell takes it in place, which
            # is the place the emitter gave a name the callee is to write; anything else
            # is assigned into as before.
            if target is not IGNORE:
                store_through(target, part)
        return value

    def __repr__(self) -> str:
        return "<std::tie>"


#: ``std::tie``: what an assignment target of several names is translated to.
tie = Tie()


class _Ignore:
    """``std::ignore``: the tie target that takes its value and keeps nothing."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<std::ignore>"


#: ``std::ignore``: skipped by :meth:`Tie.__setcall__`, as C++ skips it.
IGNORE = _Ignore()


def assign_into(target: Any, value: Any) -> Any:
    """``target = value`` where ``target`` is an object held elsewhere: copied into, in place."""
    own = getattr(target, "_assign", None)
    if callable(own):
        own(value)
    elif _vector_assigned(target, value):
        return target
    elif _refilled(target, value):
        pass
    elif isinstance(target, np.ndarray):
        target[...] = value
    elif isinstance(target, list):
        target[:] = list(value)
    elif isinstance(target, (set, dict)):
        target.clear()
        target.update(value)
    elif hasattr(target, "__dict__") and not isinstance(value, (int, float, str, bool)):
        target.__dict__.update(copy.copy(value).__dict__)
    else:
        raise TypeError(
            f"a {type(target).__name__} returned by value cannot be assigned to in place"
        )
    return value


def _refilled(target: Any, value: Any) -> bool:
    """A container set in place: ``v = {1, 2}`` of a ``std::vector`` is C++'s
    ``operator=(initializer_list)``, and ``v = w`` its copy assignment - both of which fill the
    container the variable already is, unlike a new one, which nothing else points at."""
    if isinstance(target, (list, set, dict, np.ndarray)):
        return False  # Python's own containers are filled in place by the branches below
    from .containers import _ObjectVector, _Vector

    if isinstance(target, (_ObjectVector, _Vector)) and type(value) is type(target):
        return False
    filled = getattr(target, "assign", None)
    if callable(filled) and _refillable(value, target):
        if value is not target:
            filled(list(value) if isinstance(value, tuple) else value)
        return True
    clear, insert = getattr(target, "clear", None), getattr(target, "insert", None)
    if not (callable(clear) and callable(insert)) or not _copied_elements(value, target):
        return False
    clear()
    for one in value:
        insert(one)
    return True


def _copied_elements(value: Any, target: Any) -> bool:
    """Does ``value`` hold the elements ``target.insert`` takes, so that clearing ``target``
    and inserting each is C++'s copy assignment of one container into another - a sequence,
    or a container of the target's own C++ kind, ``set<float> = set<float>``?

    The kit's containers iterate their elements, a map's pairs among them, so a container of
    the target's kind is copied element by element into the object the target already is.
    An unordered spelling is that kind too: it holds the same elements in an order C++
    promises nothing of, so a ``std::multiset`` a field's entry keeps takes the
    ``std::unordered_multiset`` a macro assigned to it, element by element, as the copy
    assignment of one into the other does.
    """
    if isinstance(value, (list, tuple)):
        return True
    kind = getattr(target, "__cpp_name__", None)
    return kind is not None and _same_container(getattr(value, "__cpp_name__", None), kind)


def _same_container(theirs: Any, mine: str) -> bool:
    """Whether two C++ container names are one container, however either is ordered."""
    return isinstance(theirs, str) and theirs.replace("unordered_", "", 1) == mine.replace(
        "unordered_", "", 1
    )


def _refillable(value: Any, target: Any) -> bool:
    """Is ``value`` what ``target.assign`` takes: a list of its elements, a container of the
    same kind, which is copied into it as C++ copies one container into another, or a
    ``std::pair``, which one class of pair fills from another?"""
    if isinstance(value, (list, tuple)) or type(value) is type(target):
        return True
    if _is_pair(value) and _is_pair(target):
        return True
    return _is_container(value) and _is_container(target)


def _is_container(value: Any) -> bool:
    """Is ``value`` one of the runtime's containers? A macro's ``std::vector`` and ``RVec``
    are one container to C++, so one fills from the other, and a field held as the file
    spells its type takes the macro's own."""
    from .containers import _Container  # asked here: the containers import this module

    return isinstance(value, _Container)


def _is_pair(value: Any) -> bool:
    """Is ``value`` a ``std::pair``? Two classes of pair stand for the one C++ type - the
    runtime's container one and the plain one a declaration makes - so one fills from the
    other, as C++'s ``operator=`` copies a pair into a pair."""
    return hasattr(value, "first") and hasattr(value, "second")


def _vector_assigned(target: Any, value: Any) -> bool:
    """Registered native factories supply layouts; foreign objects never load their adapters."""
    from .containers import _ObjectVector, _Vector

    if type(value) in (list, tuple) and isinstance(target, (_ObjectVector, _Vector)):
        target.assign(value)
        return True
    return _assigned_vector(target, value)


def assign_vector(
    target: Any, value: Any, through_pointer: bool = False, copy_on_decline: bool = True,
) -> Any:
    """Keep raw self-assignment native; declined pointer stores retain RHS-copy/hook order."""
    if _vector_assigned(target, value):
        return target
    copied = value_copy(value) if copy_on_decline else value
    return store_through(target, copied) if through_pointer else assign_into(target, copied)


def forward_as_tuple(*items: Any) -> tuple:
    """``std::forward_as_tuple(a, b)``: the arguments as one tuple, as the call it is
    handed to takes them - ``m.emplace(std::forward_as_tuple(1, "x"), 2)``."""
    return tuple(items)
