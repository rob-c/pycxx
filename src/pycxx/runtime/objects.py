"""What a translation calls for objects, pointers and arrays: the standard's, over :mod:`cppstd`.

The helpers here are what plain C++ means by ``delete``, placement ``new``
and ``*p``; a dialect's runtime may export its own of the same name for its
library's objects, which a translation in that dialect then calls instead.
"""

from __future__ import annotations

import atexit as atexit
import functools
import operator
from typing import Any as Any

import numpy as np

from pycxx.std.buffers import CharBuffer as CharBuffer
from pycxx.std.buffers import copied as copied
from pycxx.std.buffers import filled as filled
from pycxx.std.buffers import text_into as text_into
from pycxx.std.containers import string as _std_string
from pycxx.std.objects import AN_OBJECT as AN_OBJECT
from pycxx.std.objects import DTYPES as DTYPES
from pycxx.std.objects import INTEGRAL as INTEGRAL
from pycxx.std.objects import REAL as REAL
from pycxx.std.objects import UNGIVEN as UNGIVEN
from pycxx.std.objects import Candidate as Candidate
from pycxx.std.objects import CArray as CArray
from pycxx.std.objects import CppException as CppException
from pycxx.std.objects import CTextArray as CTextArray
from pycxx.std.objects import NullPointer as NullPointer
from pycxx.std.objects import Overloaded as Overloaded
from pycxx.std.objects import Pair as Pair
from pycxx.std.objects import Position as Position
from pycxx.std.objects import _comparison as _comparison
from pycxx.std.objects import _fill as _fill
from pycxx.std.objects import _filled as _filled
from pycxx.std.objects import _fits as _fits
from pycxx.std.objects import _flat as _flat
from pycxx.std.objects import _object_array as _object_array
from pycxx.std.objects import _walked as _walked
from pycxx.std.objects import accumulate_op as accumulate_op
from pycxx.std.objects import advance as advance
from pycxx.std.objects import all_of_range as all_of_range
from pycxx.std.objects import any_of_range as any_of_range
from pycxx.std.objects import array as array
from pycxx.std.objects import binary_search_range as binary_search_range
from pycxx.std.objects import c_text as c_text
from pycxx.std.objects import clamp as clamp
from pycxx.std.objects import convertible as convertible
from pycxx.std.objects import copy_sharing as copy_sharing
from pycxx.std.objects import count_if_range as count_if_range
from pycxx.std.objects import count_range as count_range
from pycxx.std.objects import distance_range as distance_range
from pycxx.std.objects import dynamic_cast as dynamic_cast
from pycxx.std.objects import equal_ranges as equal_ranges
from pycxx.std.objects import extreme_range as extreme_range
from pycxx.std.objects import fill_n_at as fill_n_at
from pycxx.std.objects import fill_range as fill_range
from pycxx.std.objects import find_if_range as find_if_range
from pycxx.std.objects import find_range as find_range
from pycxx.std.objects import for_each_range as for_each_range
from pycxx.std.objects import function_template as function_template
from pycxx.std.objects import generate_range as generate_range
from pycxx.std.objects import iota_range as iota_range
from pycxx.std.objects import iterate as iterate
from pycxx.std.objects import lower_bound_range as lower_bound_range
from pycxx.std.objects import moved_at_once as moved_at_once
from pycxx.std.objects import moved_in as moved_in
from pycxx.std.objects import none_of_range as none_of_range
from pycxx.std.objects import null_of as null_of
from pycxx.std.objects import pointee as pointee
from pycxx.std.objects import postinc as postinc
from pycxx.std.objects import poststep as poststep
from pycxx.std.objects import preinc as preinc
from pycxx.std.objects import prestep as prestep
from pycxx.std.objects import range_length as range_length
from pycxx.std.objects import remove_if_range as remove_if_range
from pycxx.std.objects import remove_range as remove_range
from pycxx.std.objects import removed_text as removed_text
from pycxx.std.objects import replace_if_range as replace_if_range
from pycxx.std.objects import replace_range as replace_range
from pycxx.std.objects import reverse_range as reverse_range
from pycxx.std.objects import set_attr as set_attr
from pycxx.std.objects import set_item as set_item
from pycxx.std.objects import shared_from as shared_from
from pycxx.std.objects import shared_released as shared_released
from pycxx.std.objects import size_of as size_of
from pycxx.std.objects import sort_range as sort_range
from pycxx.std.objects import sorted_range as sorted_range
from pycxx.std.objects import stepped_iterator as stepped_iterator
from pycxx.std.objects import throw as throw
from pycxx.std.objects import unique_range as unique_range
from pycxx.std.objects import upper_bound_range as upper_bound_range
from pycxx.std.objects import value_copy as value_copy
from pycxx.std.references import store_through as _store_through

from ..errors import Refusal as Refusal

__all__ = [
    "CArray",
    "moved_in",
    "filled",
    "copied",
    "shared_from",
    "shared_released",
    "Position",
    "count_range",
    "distance_range",
    "range_length",
    "extreme_range",
    "find_if_range",
    "replace_if_range",
    "array",
    "char_array",
    "CTextArray",
    "c_text",
    "convertible",
    "function_template",
    "UNGIVEN",
    "Overloaded",
    "delete",
    "construct_at",
    "Unconstructed",
    "construct_into",
    "construct_array_into",
    "reset_pointer",
    "sizeof_value",
    "value_copy",
    "copy_sharing",
    "dynamic_cast",
    "set_item",
    "null_of",
    "set_attr",
    "Pair",
    "iterate",
    "sort_range",
    "sorted_range",
    "reverse_range",
    "replace_range",
    "generate_range",
    "iota_range",
    "for_each_range",
    "all_of_range",
    "any_of_range",
    "binary_search_range",
    "clamp",
    "count_if_range",
    "find_range",
    "lower_bound_range",
    "none_of_range",
    "remove_if_range",
    "removed_text",
    "remove_range",
    "stepped_iterator",
    "unique_range",
    "upper_bound_range",
    "fill_n_at",
    "fill_range",
    "moved_at_once",
    "advance",
    "accumulate_op",
    "equal_ranges",
    "size_of",
    "CppException",
    "throw",
    "deref",
    "pointee",
    "preinc",
    "postinc",
    "poststep",
    "prestep",
    "INTEGRAL",
    "REAL",
    "AN_OBJECT",
    "require_concrete",
    "uninstantiated",
    "typeid_unresolved",
    "sizeof_unresolved",
    "alignof_unresolved",
    "unresolved_static",
    "what_of",
    "char_joined",
    "default_filled",
    "inherited",
    "base_member",
    "release",
    "set_heuristic",
]


def char_array(shape: Any, init: Any = None) -> Any:
    """``char name[2][8]``: the characters as one buffer of the shape declared.

    A ``char[N][M]`` is N rows of M bytes, not an array of C strings: ``name[i]``
    is a view of row ``i`` - the C string that row holds, which ``strcpy`` and
    ``&name[i][0]`` write in place - and ``name[i][j]`` its j-th byte. Each
    string of ``init`` is copied into a row of its own, NUL and all, as C
    initialises it; a braced list of characters fills the buffer in its own
    order, since that is the order C lays them down in.
    """
    out = np.zeros(tuple(int(size) for size in shape), dtype=np.int8).view(CharBuffer)
    if init is None:
        return out
    flat = out.reshape(-1)
    rows = flat.reshape(-1, out.shape[-1])
    for index, item in enumerate(_flat(init)):
        if isinstance(item, str):
            text_into(rows[index], item)
        else:
            flat[index] = int(item)
    return out


def inherited(obj: Any, name: str, host: Any) -> Any:
    """``f(...)`` in a method of a class derived from a library's class: the member ``f`` the
    object has - its class's or a base's, as C++ looks in the class first - or else the
    library's function of that name."""
    if hasattr(type(obj), name) or name in getattr(obj, "__dict__", ()):  # a data member too
        return getattr(obj, name)
    return getattr(host, name)


def base_member(base: Any, name: str, obj: Any) -> Any:
    """``Base::f(...)`` in a method: ``Base``'s own ``f`` called on this object - or, for a
    static member, the function itself."""
    import inspect

    raw = inspect.getattr_static(base, name)
    if isinstance(raw, (staticmethod, classmethod)) or not hasattr(raw, "__get__"):
        return getattr(base, name)
    return raw.__get__(obj, base)


#: cppyy's heuristic memory policy: off since ROOT 6.40 unless a program turns it on again.
HEURISTIC = False


def set_heuristic(enabled: bool) -> bool:
    """``ROOT.SetHeuristicMemoryPolicy``: turn the heuristic on or off; whether it was."""
    global HEURISTIC
    before, HEURISTIC = HEURISTIC, bool(enabled)
    return before


def release(obj: Any) -> None:
    """A call handing an instance to a non-const pointer parameter: with the heuristic on,
    the C++ side is assumed to keep it, so ``del`` leaves it alone - though an explicit
    ``TClass::Destructor`` still runs the destructor, as cppyy's proxy allows."""
    if HEURISTIC and hasattr(obj, "__dict__"):
        obj.__dict__["_cxx_released"] = True


#: The namespaces a program's globals live in: the objects C++ destroys when a program exits.
STATIC: list[dict[str, Any]] = []


def static_storage(namespace: dict[str, Any]) -> None:
    """Say that ``namespace`` holds a program's globals, whose objects - and no others - have
    their destructors run as the program exits."""
    if not any(held is namespace for held in STATIC):
        STATIC.append(namespace)


def exiting() -> None:
    """At exit C++ destroys the objects of static storage and nothing else: an object made with
    ``new`` and never deleted - one a ROOT tree still points at - never has its destructor run.

    Run destructors in reverse order while their modules and output streams are
    still available. Waiting for Python to clear module dictionaries loses the
    effects of destructors on cyclic objects. Aliases must only be destroyed once.
    """
    from .namespace import DECLARED

    kept = [value for namespace in STATIC for value in list(namespace.values())]
    for declared in list(DECLARED.values()):
        if isinstance(declared, type) and "_cxx_released" in declared.__dict__:
            type.__setattr__(declared, "_cxx_released", True)
    globals_ = {id(value): value for value in kept if hasattr(type(value), "_cxx_released")}
    for value in reversed(globals_.values()):
        held = getattr(value, "__dict__", None)
        if isinstance(held, dict) and not held.setdefault("_cxx_released", False):
            delete(value)


atexit.register(exiting)


def delete(obj: Any) -> bool:
    """``delete p``: a class's destructor runs, if it has one - and whether it had."""
    destructor = getattr(obj, "_destruct", None)
    if callable(destructor):
        destructor()
        return True
    return False


def construct_at(container: Any, index: Any, obj: Any) -> Any:
    """``new (&a[i]) T(args)``: ``obj`` put in slot ``index`` of ``container``.

    Placement new is handed the memory of slot ``i``; here the object is built
    first and the container given it, which is the same container of the
    same objects afterwards.
    """
    container[index] = obj
    return obj


def construct_into(pointer: Any, obj: Any) -> Any:
    """``new (where) T(args)`` where ``where`` is no element of an array: ``obj`` stored in
    the memory the pointer designates, and given back as the new-expression's value.

    That memory is the cell a translation keeps a value in - ``void *where`` handed to a
    field's ``ConstructValue`` is one - so the object takes the cell's value, which is
    what a reader through the same pointer then finds there.
    """
    return _store_through(pointer, obj)


def construct_array_into(pointer: Any, values: Any) -> Any:
    """``new (where) T[n]{a, b}``: the whole array put where the pointer designates.

    Placement new of an array writes every element from the memory's first one, which a
    store of the array as one value would not do: the pointer designates the first element,
    so the values go in one at a time, as many as were given.
    """
    target = _designated(pointer)
    flat = values.reshape(-1) if isinstance(values, np.ndarray) else list(values)
    if isinstance(target, (np.ndarray, list)):
        target[: len(flat)] = flat
        return values
    assign = getattr(target, "assign", None)
    if callable(assign) and not hasattr(target, "_assign"):
        # A library's fixed-size array - a ``std::array`` a field's entry holds - keeps
        # its items where they are: its own ``assign`` writes them one by one, where a
        # slice of it would be a copy that writes nothing back.
        assign(flat)
        return values
    return _store_through(pointer, values)


def _designated(pointer: Any) -> Any:
    """The array a pointer into memory designates: itself, or what a cell of it holds."""
    target = pointer
    for _step in range(4):
        if isinstance(target, (np.ndarray, list)):
            return target
        inner = getattr(target, "value", None)
        if inner is None or inner is target:
            return target
        target = inner
    return target


def reset_pointer(held: Any, replacement: Any = None) -> Any:
    """``p.reset(q)``: what ``p`` held destroyed there and then, and ``q`` held afterwards.

    ``unique_ptr::reset`` ends the pointee's life at once - not as the holder's scope ends -
    which is what a program reusing its memory, or reopening the file it wrote, depends on.
    The kit keeps a smart pointer as the object it holds, so what ends is the object itself.
    """
    if held is not None:
        shared_released(held)
        delete(held)
    return replacement


def deref(pointer: Any) -> Any:
    """``*p`` when the type of ``p`` was not known: a cell's value, an array's first element.

    A library object that holds a value as a cell does says so with a true
    ``_cint_cell``.
    """
    if isinstance(pointer, (np.ndarray, list)):
        return pointer[0]  # a C array
    return held(pointer)


def held(pointer: Any) -> Any:
    """What a cell, a reference, an iterator or a library's value holder holds - or
    ``pointer`` itself.

    A container's iterator is a container and a position, and reading through one -
    ``*it`` in a compare loop over ``it->first``-style pairs - is the element at that
    position, which is what its own read-through answers; without this, a call handed
    ``*it`` would see the iterator and rank no overload for it, and a ``a == b`` over
    two iterators compares the iterators.
    """
    named = type(pointer).__name__ in ("Cell", "ItemRef", "AttrRef")
    if hasattr(pointer, "value") and (named or getattr(pointer, "_cint_cell", False)):
        return pointer.value
    if hasattr(pointer, "_position") and hasattr(pointer, "__deref__"):
        return pointer.__deref__()
    return pointer


def what_of(error: Any) -> Any:
    """``e.what()``: the object's own where it has one - a thrown value's, a class of the
    program's - and else the message of the Python exception a library raised, which is
    what the C++ exception it stands for would say."""
    own = getattr(error, "what", None)
    if callable(own):
        return own()
    given = getattr(error, "args", ())
    return str(given[0]) if len(given) == 1 else str(error)


#: What a ``char`` is when a translated program runs: a number, of Python's or of an array's.
_CHARS = (int, np.integer)

#: What text is when one runs: Python's own, and the ``std::string`` a container holds.
_TEXTS = (str, _std_string)


def char_joined(left: Any, right: Any) -> Any:
    """``left + right`` where one is a ``char`` and what the other is was not known when the
    program was translated.

    A ``char`` is the number of its character here. Added to a number it is that number, as
    it is in C++; added to text - the element of a ``std::vector<std::string>``, what a
    library's call gave - it is the character joined on, which is what the string's own
    ``operator+`` does and Python's ``str`` would refuse a number.
    """
    if isinstance(right, _CHARS) and isinstance(left, _TEXTS):
        return left + chr(right)
    if isinstance(left, _CHARS) and isinstance(right, _TEXTS):
        return chr(left) + right
    return left + right


class Unconstructed:
    """The storage of a namespace-scope object before its constructor has run.

    C++ zero-initialises static storage before any dynamic initialisation, so
    a constructor that runs earlier may read or write a global declared below
    it. A field read before the object is built is zero; a write is kept until
    the real object replaces this stand-in at its declaration.
    """

    __slots__ = ("_fields",)

    def __init__(self) -> None:
        object.__setattr__(self, "_fields", {})

    def __getattr__(self, name: str) -> Any:
        fields = object.__getattribute__(self, "_fields")
        return fields.get(name, 0)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__getattribute__(self, "_fields")[name] = value


def default_filled(made: Any, default: Any) -> Any:
    """``std::vector<T> v(n)`` of a class the container does not know how to build: ``made``,
    with each element it left empty the object ``default()`` builds - one each, as C++
    constructs them in their place, and none where the container built its own."""
    for index in range(len(made)):
        if made[index] is None:
            moved_in(functools.partial(operator.setitem, made, index), default())
    return made


def sizeof_value(value: Any) -> int:
    """``sizeof(x)`` where the type of ``x`` was not one the translation could name - the
    parameter of a generic lambda, whose size C++ works out per call, and this answers
    at run, where the value is the call's own.

    That answer is the width of the value as it is: a NumPy scalar's own width, a real the
    eight bytes of the double the runtime holds every real as.  A Python integer serves
    the ints of every width C++ has and is the size of none of them, so it is refused.
    """
    if isinstance(value, np.floating | np.integer):
        return int(value.dtype.itemsize)
    if isinstance(value, float):
        return 8
    raise TypeError(
        "sizeof of a value the translation could not type, which at run is neither a real "
        "nor a NumPy scalar; write the type out or pass a typed value instead"
    )


def require_concrete(obj: Any) -> None:
    """Refuse an instance of a C++ class that still leaves a pure virtual member unimplemented.

    A Python subclass that supplies the member is concrete, as a C++ derived class that
    overrides it is; the walk reads the `_cxx_pure_` and `_cxx_methods_` markers the class
    generator emits, and a name in a Python subclass's own dictionary counts as an override.
    """
    missing: set[str] = set()
    for klass in reversed(type(obj).__mro__):
        own = set(klass.__dict__.get("_cxx_pure_", ()))
        missing |= own
        for row in klass.__dict__.get("_cxx_methods_", ()):
            if row[0] not in own:
                missing.discard(row[0])
        for name in list(missing):
            if name in klass.__dict__ and name not in own:
                missing.discard(name)
    if missing:
        raise TypeError("Missing pure virtual overrides for " + ", ".join(sorted(missing)) + ".")


def uninstantiated(template: str, why: str) -> None:
    """A template used where its arguments were not worked out, whose body needs them.

    Each instance of a template is translated with its arguments in; the
    template itself, for a use whose arguments the translator could not
    tell, only where its body does not depend on them. Where it does, using
    it is refused here, when it is used, with the reason the body could not
    be written.
    """
    raise Refusal(f"{template}, used where its template arguments are not known: {why}")


def sizeof_unresolved(parameter: str) -> int:
    """``sizeof`` of a template parameter - or of a type one of its members names,
    ``typename T::ValueType`` - in the body written for the template's stand-in.

    Every instance of the template is translated with its argument in, so an instance sizes
    the real type; the stand-in is what is left where nothing gave the template arguments,
    and asking it is refused here, naming what could not be sized.
    """
    raise Refusal(
        f"sizeof of {parameter}, which the template's own body cannot name: each instance is "
        "translated with its argument in, and a use of the template without arguments is "
        "what this is"
    )


def alignof_unresolved(parameter: str) -> int:
    """``alignof`` of a template parameter, refused as :func:`sizeof_unresolved` is."""
    raise Refusal(
        f"alignof of {parameter}, which the template's own body cannot name: each instance is "
        "translated with its argument in, and a use of the template without arguments is "
        "what this is"
    )


class unresolved_static:
    """A static data member of a template's stand-in, its value ``sizeof(T)`` or ``alignof(T)``
    of a parameter no stand-in can size.

    A class body runs its members' initialisers when the class is made, so the stand-in
    cannot carry the refusing call as its value - the module would refuse at its import,
    before any instance is made. The descriptor keeps the call back to the first read:
    every instance gives the member its real value, and only a program that reaches for
    the stand-in's own is refused, in the sentence the call raises.
    """

    __slots__ = ("_name", "_what", "_parameter")

    def __init__(self, name: str, what: str, parameter: str) -> None:
        self._name = name
        self._what = what
        self._parameter = parameter

    def __get__(self, obj: Any, owner: Any) -> Any:
        raise Refusal(
            f"{self._what} of the template parameter {self._parameter}, which {self._name}'s own "
            "stand-in cannot name: each instance is translated with its argument in, and a use of "
            "the template without arguments is what this is"
        )


def typeid_unresolved(parameter: str) -> Any:
    """``typeid(T)`` of a template parameter, in the template's own body.

    Each instance of a template is translated with its arguments in, so a body that asks
    ``typeid`` of a parameter is answered there - ``typeid_of('int')``. The template itself
    is written once, for a use whose arguments nothing worked out, and asking this there is
    refused when it happens, with the parameter's own name.
    """
    raise Refusal(
        f"typeid of the template parameter {parameter}, which the template's own body cannot "
        "name: each instance is translated with its argument in, and a use of the template "
        "without arguments is what this is"
    )
