"""Objects, arrays and overloads: the C++ a translation leans on that is not arithmetic.

Arrays of numbers are NumPy arrays of the declared width (``double`` is
``float64``, ``float`` is ``float32``, ``int`` is ``int32``), so ``&a[3]`` is
the view ``a[3:]`` and a ROOT function writing into it writes into ``a``.
Arrays of anything else are lists. :class:`Overloaded` is C++ overloading:
one Python name that picks, by the number and then the types of its
arguments, which of several translated functions to call.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import operator
from array import array as NumericArray
from collections.abc import Callable as Callable
from collections.abc import Iterable as Iterable
from collections.abc import Iterator as Iterator
from enum import Enum
from types import FunctionType
from typing import Any as Any
from typing import ClassVar as ClassVar

import numpy as np

from .buffers import CharBuffer as CharBuffer
from .cells import Cell as Cell
from .cells import ItemRef as ItemRef
from .cells import is_holding as is_holding
from .ranges import filled_at_once
from .ranges import moved_at_once as moved_at_once
from .valuecopy import copy_sharing as copy_sharing
from .valuecopy import value_copy as value_copy

__all__ = [
    "AN_OBJECT",
    "CTextArray",
    "c_text",
    "array",
    "CArray",
    "moved_in",
    "shared_from",
    "shared_released",
    "convertible",
    "function_template",
    "UNGIVEN",
    "Overloaded",
    "value_copy",
    "copy_sharing",
    "dynamic_cast",
    "set_item",
    "null_of",
    "NullPointer",
    "set_attr",
    "Pair",
    "iterate",
    "sort_range",
    "sorted_range",
    "reverse_range",
    "replace_range",
    "equal_ranges",
    "size_of",
    "generate_range",
    "iota_range",
    "accumulate_op",
    "for_each_range",
    "count_if_range",
    "find_range",
    "Position",
    "find_if_range",
    "extreme_range",
    "count_range",
    "distance_range",
    "range_length",
    "replace_if_range",
    "all_of_range",
    "any_of_range",
    "none_of_range",
    "lower_bound_range",
    "upper_bound_range",
    "binary_search_range",
    "remove_range",
    "remove_if_range",
    "removed_text",
    "stepped_iterator",
    "unique_range",
    "clamp",
    "fill_n_at",
    "fill_range",
    "moved_at_once",
    "advance",
    "CppException",
    "throw",
    "pointee",
    "preinc",
    "postinc",
    "poststep",
    "prestep",
    "INTEGRAL",
    "REAL",
]

class _Ungiven:
    """The default of a parameter whose C++ default is worked out at each call."""

    def __repr__(self) -> str:
        return "UNGIVEN"


#: What a parameter holds when the call gave it nothing and its default is yet to be made.
UNGIVEN = _Ungiven()

#: The character types, whose arrays are :class:`~.buffers.CharBuffer` s.
CHARACTERS = frozenset({"char", "signed char", "unsigned char"})

#: The NumPy type an array of each C++ arithmetic type is made of.
DTYPES = {
    "bool": np.bool_,
    "char": np.int8,
    "signed char": np.int8,
    "unsigned char": np.uint8,
    "short": np.int16,
    "unsigned short": np.uint16,
    "int": np.int32,
    "unsigned int": np.uint32,
    "long": np.int64,
    "unsigned long": np.uint64,
    "long long": np.int64,
    "unsigned long long": np.uint64,
    "float": np.float32,
    "double": np.float64,
    "long double": np.float64,
    # The ``<cstdint>`` spellings, which a macro declares a variable with just as readily -
    # and ROOT's own tests do - so the bytes of one are read at the width it names.
    "std::int8_t": np.int8,
    "std::uint8_t": np.uint8,
    "std::int16_t": np.int16,
    "std::uint16_t": np.uint16,
    "std::int32_t": np.int32,
    "std::uint32_t": np.uint32,
    "std::int64_t": np.int64,
    "std::uint64_t": np.uint64,
    "int8_t": np.int8,
    "uint8_t": np.uint8,
    "int16_t": np.int16,
    "uint16_t": np.uint16,
    "int32_t": np.int32,
    "uint32_t": np.uint32,
    "int64_t": np.int64,
    "uint64_t": np.uint64,
    "std::size_t": np.uint64,
    "size_t": np.uint64,
    # ``std::byte`` is an enumeration of ``unsigned char``: its array is the memory a
    # page sink fills, one byte an element, and not a list of objects.
    "std::byte": np.uint8,
}


class CArray(np.ndarray):  # type: ignore[misc]
    """A C array of numbers: its elements read as Python's numbers, which keep the width
    C's arithmetic gives them.

    NumPy's own scalar of an array's width, since NumPy 2, holds a Python number added
    to it at that width too - a ``double`` accumulated with a ``float`` element would
    round to the float and lose its tail, where C widens the element and keeps the
    double. An element read is therefore a plain Python number of exactly the value C
    reads; a slice is the view into the same memory a pointer into the array is, as it
    ever was.
    """

    def __getitem__(self, index: Any) -> Any:
        found = super().__getitem__(index)
        return _as_c_reads(found) if isinstance(found, np.generic) else found

    def __iter__(self) -> Iterator[Any]:
        for found in super().__iter__():
            yield _as_c_reads(found) if isinstance(found, np.generic) else found


def _as_c_reads(found: Any) -> Any:
    """A NumPy scalar as the plain Python number of the same value."""
    if isinstance(found, (np.bool_, np.integer)):
        return bool(found) if isinstance(found, np.bool_) else int(found)
    if isinstance(found, np.floating):
        return float(found)
    return complex(found) if isinstance(found, np.complexfloating) else found


def _filled(shape: tuple[int, ...], make: Callable[[], Any]) -> ObjectArray:
    """Rows of elements, every level one C++ destroys as its scope ends - ``A a[2][3]``."""
    if len(shape) == 1:
        return ObjectArray(make() for _ in range(shape[0]))
    return ObjectArray(_filled(shape[1:], make) for _ in range(shape[0]))


def _flat(items: Any) -> list[Any]:
    if isinstance(items, (list, tuple)):
        return [value for item in items for value in _flat(item)]
    return [items]


def array(ctype: str, shape: Any, init: Any = None, make: Callable[..., Any] | None = None) -> Any:
    """A C array of ``ctype`` - zeros, or ``init`` padded with zeros as C pads it.

    ``shape`` is a length or a tuple of them; ``make`` builds each element of
    an array of objects, which is a (nested) list.
    """
    dims = tuple(int(n) for n in shape) if isinstance(shape, (tuple, list)) else (int(shape),)
    dtype = DTYPES.get(ctype)
    if dtype is None:
        held = _object_array(dims, init, make)
        held.ctype = ctype
        return held
    out = np.zeros(dims, dtype=dtype)
    if ctype in CHARACTERS:  # memory a char* writes C strings into: :mod:`.buffers`
        out = out.view(CharBuffer)
    else:  # numbers, whose elements C reads at the width of its own arithmetic
        out = out.view(CArray)
    if init is not None:
        _fill(out, init)
    return out


def _fill(out: Any, init: Any) -> None:
    if out.ndim == 1:
        values = _flat(init)[: out.shape[0]]
        out[: len(values)] = values
        return
    for row, values in zip(out, init, strict=False):
        _fill(row, values)


class ObjectArray(list[Any]):
    """A C array of objects: ``A a[3]``, and what a ``std::unique_ptr<A[]>`` holds.

    C++ destroys an array's elements as the array's scope ends, the last one
    first, which is what :meth:`_destruct` does - the translated local is put
    in a ``try`` whose ``finally`` runs it (:mod:`xrdroot.pycxx.emit_vars`). The
    elements are taken out as they are destroyed, as the storage C++ gives
    back with them, so a second call has nothing left to do.
    """

    __slots__ = ("ctype",)

    #: The type of its elements, which is how an overload for arrays of them is chosen.
    ctype: str

    def _destruct(self) -> None:
        while self:
            item = self.pop()
            destruct = getattr(item, "_destruct", None)
            if destruct is not None:
                destruct()


def _is_enumeration(make: Any) -> bool:
    return isinstance(make, type) and issubclass(make, Enum)


def _enumerator(value: int = 0) -> int:
    """An element of an array of an enumeration: zero unless it was given a constant."""
    return value


def _object_array(
    dims: tuple[int, ...], init: Any, make: Callable[..., Any] | None
) -> ObjectArray:
    if _is_enumeration(make):
        make = _enumerator  # a host's enumeration, whose constants are the values themselves
    if init is None:
        return _filled(dims, make or (lambda: None))
    values = iter(init)
    out = ObjectArray()
    for _ in range(dims[0]):
        value = next(values, UNGIVEN)
        if len(dims) > 1:
            row = None if value is UNGIVEN else value
            out.append(_object_array(dims[1:], row, make))
        elif value is UNGIVEN:
            out.append(make() if make is not None else None)
        elif make is not None and isinstance(value, (str, int, float)):
            out.append(make(value))
        else:
            out.append(value)
    return out


#: What an argument for an integer parameter may be: a Python or a NumPy integer.
INTEGRAL = (int, np.integer)

#: What an argument for a floating parameter may be: any real number.
REAL = (int, float, np.integer, np.floating)


class _ObjectKind(type):
    """The kind of an argument for an object parameter: anything but a number or a string."""

    def __instancecheck__(cls, value: Any) -> bool:
        return not isinstance(value, (int, float, str, bytes, np.number))


class AN_OBJECT(metaclass=_ObjectKind):
    """What an argument for a parameter of a class type may be: an object, or a null pointer -
    so ``Track(const Track &)`` is not chosen for ``Track(1.5)`` over ``Track(Float_t)``."""


class NullPointer:
    """A null pointer of a named class - ``(T *)0`` - kept for the choice it makes.

    A bare ``None`` is a null pointer to every class at once, so a call to a set of overloads
    taking ``T *`` and ``U *`` had no argument to choose by and took the first declaration. The
    class the cast was written with is the argument's type, and the callee is handed ``None``:
    the name is for ranking only, and nothing is ever dereferenced through it.
    """

    __slots__ = ("cxx_name",)

    def __init__(self, cxx_name: str) -> None:
        self.cxx_name = cxx_name

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return f"null {self.cxx_name}"


def null_of(cxx_name: str) -> NullPointer:
    """A null pointer to ``cxx_name`` - the class a ``(T *)0`` cast was written with."""
    return NullPointer(cxx_name + "*")


def _unpointed(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """The arguments as the function of an overload set receives them: a named null is ``None``."""
    if not any(isinstance(value, NullPointer) for value in args):
        return args
    return tuple(None if isinstance(value, NullPointer) else value for value in args)


#: One function of an overload set: it, its fewest and most arguments, their kinds, and the
#: C++ type each object parameter is declared with - ``None`` for one that takes anything.
Candidate = tuple[Callable[..., Any], int, int, tuple[Any, ...], tuple[str | None, ...]]


class _BoundOverload:
    """Selecting a prototype on an instance must retain its implicit receiver."""

    def __init__(self, methods: Overloaded, obj: Any) -> None:
        self.methods, self.obj = methods, obj

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.methods(self.obj, *args, **kwargs)

    def __overload__(self, signature: str, const: bool | None = None) -> _BoundOverload:
        return _BoundOverload(self.methods.__overload__(signature, const), self.obj)


def _normal_signature(text: str) -> str:
    return "".join(text.replace("std::", "").split())


#: Python queries the opposite comparison on the right operand.
_REVERSED = {
    "__lt__": "__gt__", "__le__": "__ge__", "__eq__": "__eq__",
    "__gt__": "__lt__", "__ge__": "__le__", "__ne__": "__ne__",
}


class Overloaded:
    """A C++ overload set: calls go to the candidate the arguments fit, an exact type first.

    Each candidate is ``(function, fewest, most, kinds, declared)``: how many
    arguments it takes with and without its defaults, what Python types each
    argument must be (``None`` for anything), and the C++ type each object
    parameter is declared with. As a class attribute it binds like a method, so
    overloaded members and constructors work too.

    Arity and Python kinds only say *an object*: a ``Print(const Values &)``, a
    ``Print(const std::vector<Values> &)`` and a ``Print(const std::vector<int> &)``
    all accept any object, so the first of them would take a vector. C++ ranks an
    exact match over a conversion, and a value here knows the C++ type it is - a
    container from its ``__cpp_name__``, a program's class from the layout the
    translation wrote - so a candidate whose declared types all match wins before
    the first that merely fits. After it comes the conversion to the nearest base class:
    a ``TH2D *`` goes to the overload for a ``TH2 *`` before the one for a ``TH1 *``.
    """

    def __init__(
        self,
        name: str,
        *candidates: Candidate,
        signatures: tuple[tuple[str, bool], ...] = (),
        doc: str = "",
        static: bool = False,
    ) -> None:
        self.name = name
        self.candidates = candidates
        self.static = static
        if candidates:
            # Namespace exporters recognise functions defined in the executing translation.
            self.__module__ = getattr(candidates[0][0], "__module__", __name__)
        self.signatures = signatures
        if doc:
            self.__doc__ = doc
        elif signatures:
            self.__doc__ = "\n".join(f"{name}({sig})" for sig, _ in signatures)

    def __overload__(self, signature: str, const: bool | None = None) -> Overloaded:
        """Keep an overload set when the selection only restricts receiver qualification."""
        if not isinstance(signature, str):
            raise TypeError("A C++ prototype must be a string.")
        keys = [
            i for i, (spelling, cv) in enumerate(self.signatures)
            if (signature == ":any:" or _normal_signature(signature) == _normal_signature(spelling))
            and (const is None or cv == const)
        ]
        if not keys:
            raise LookupError(f"No {self.name} overload matches ({signature}).")
        result = Overloaded(self.name, *(self.candidates[i] for i in keys))
        result.signatures = tuple(self.signatures[i] for i in keys)
        return result

    @staticmethod
    def extend(previous: Any, value: Any) -> Any:
        """Opening a namespace again replaces just the prototypes declared again."""
        if previous is None or previous is value:
            return value
        left, right = _as_set(previous), _as_set(value)
        if left is None or right is None:
            return value
        merged = dict(zip(left.signatures, left.candidates, strict=True))
        merged.update(zip(right.signatures, right.candidates, strict=True))
        return Overloaded(right.name, *merged.values(), signatures=tuple(merged))

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None or self.static:
            return self
        return _BoundOverload(self, obj)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs:
            return self._call_kwargs(args, kwargs)
        chosen = self._chosen(args)
        if chosen is None:
            raise TypeError(f"no overload of {self.name} takes {len(args)} arguments")
        try:
            return chosen[0](*_unpointed(args))
        except Exception as error:
            if self._mixed_failure(args, error):
                message = f"Overloads of {self.name} failed with different errors."
                raise TypeError(message) from error
            raise

    def _call_kwargs(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Bind keyword arguments against each overload candidate's Python signature."""
        for candidate in self.candidates:
            try:
                bound = inspect.signature(candidate[0]).bind(*args, **kwargs)
            except TypeError:
                continue
            bound.apply_defaults()
            if _accepts(candidate, bound.args):
                return candidate[0](*_unpointed(bound.args))
        raise TypeError(f"no overload of {self.name} accepts keywords {sorted(kwargs)}")

    def _mixed_failure(self, args: tuple[Any, ...], error: Exception) -> bool:
        """Keep one C++ failure intact. Mixed conversion errors retain the cause.

        Inspect rejected signatures without replaying a call that may have side effects.
        A copy constructor is an implicit candidate unless a copy or move was declared.
        """
        if not hasattr(type(error), "_cxx_layout_"):
            return False
        taking = [one for one in self.candidates if one[1] <= len(args) <= one[2]]
        viable = sum(_accepts(one, args) for one in taking)
        if viable < 2:
            return False
        if viable != len(taking):
            return True
        if self.name != "__init__":
            return False
        cls = type(args[0])
        return not any(
            kind == "constructor" and len(params) == 1
            and _normal_signature(params[0]).removeprefix("const").rstrip("&") == name
            for name, _, params, *_, kind in getattr(cls, "_cxx_methods_", ())
        )

    @staticmethod
    def boolean(value: Any) -> Any:
        """An integer supplied by a Python binding must represent a Boolean."""
        if isinstance(value, (int, np.integer)):
            if value not in (0, 1):
                raise ValueError("An integer for a C++ bool must be either 0 or 1.")
            return bool(value)
        return value

    @staticmethod
    def function_pointer(value: Any) -> None:
        """A class call operator alone cannot initialise a C function pointer."""
        if _functor(value):
            raise TypeError("Pass a function pointer or bind the functor to std::function.")

    #: Keep Python ownership and the translated destructor's release flag in sync.
    ownership = property(
        lambda obj: not obj._cxx_released,
        lambda obj, flag: setattr(obj, "_cxx_released", not flag),
    )

    @staticmethod
    def destruct(obj: Any) -> None:
        """Explicit destruction consumes ownership even when a class has no user destructor."""
        if not obj._cxx_destroyed:
            method = getattr(obj, "_destruct", None)
            if method is not None:
                method()
            obj._cxx_destroyed = True
            obj._cxx_released = True
            try:
                obj.__class__ = _destroyed_class(type(obj))
            except TypeError:
                pass

    @staticmethod
    def operator(cls: type, name: str, candidate: Candidate, reverse: bool) -> None:
        """Collect non-member overloads without replacing methods defined by the class."""
        forward = name
        if reverse:
            name = _REVERSED.get(name, "__r" + name[2:])
        current = vars(cls).get(name)
        choices: list[tuple[Candidate, bool]] = []
        if current is not None and not getattr(current, "_non_assoc", False):
            if hasattr(current, "_free_ops"):
                current._free_ops.append((candidate, reverse))
            return
        choices.append((candidate, reverse))

        def invoke(obj: Any, *others: Any) -> Any:
            for swapped in (False, True):
                args = (*others, obj) if swapped else (obj, *others)
                fitting = [c for c, rev in choices if rev == swapped and _accepts(c, args)]
                chosen = _ranked(fitting, args)
                if chosen is not None:
                    return chosen[0](*args)
            return NotImplemented

        invoke._free_ops = choices
        setattr(cls, name, invoke)
        if reverse and forward in ("__add__", "__mul__") and forward not in vars(cls):
            setattr(cls, forward, _non_assoc_stub(forward, name))

    @staticmethod
    def dispatch(obj: Any, name: str, signature: str) -> Any:
        return getattr(obj, name).__overload__(signature)

    @staticmethod
    def vector(cls: type, values: Any) -> Any:
        """Reject narrowing before NumPy can truncate or wrap the caller's numbers."""
        if isinstance(values, cls):
            return values
        dtype = getattr(cls, "dtype", None)
        if dtype is not None and dtype.kind in "iu":
            bounds = np.iinfo(dtype)
            for value in values:
                if not isinstance(value, INTEGRAL):
                    raise TypeError("An integer vector requires integral elements.")
                if not bounds.min <= int(value) <= bounds.max:
                    raise OverflowError("An element is outside the vector's integer range.")
        return cls(values)

    def _chosen(self, args: tuple[Any, ...]) -> Candidate | None:
        """The candidate a call goes to, or ``None`` where none takes this many arguments."""
        taking = [one for one in self.candidates if one[1] <= len(args) <= one[2]]
        if any(_functor(value) for value in args):
            taking = [
                one for one in taking
                if not any(t == "function" and _functor(v)
                           for t, v in zip(one[4], args, strict=False))
            ]
        fitting = [one for one in taking if _accepts(one, args)]
        if (
            taking
            and not fitting
            and self.signatures
            and any(isinstance(v, (str, float, list, dict)) for v in args)
        ):
            raise TypeError(f"No overload of {self.name} accepts these arguments.")
        if self.signatures and any(_argument_type(v) for v in args):
            fitting = self._typed_candidates(args, fitting or taking)
        return _ranked(fitting, args) or _first(fitting) or _first(taking)


    def _typed_candidates(self, args: tuple[Any, ...], taking: list[Candidate]) -> list[Candidate]:
        """Prefer exact scalar and buffer element types within the viable candidates."""
        selected = taking
        for i in _pointers_first(args):
            value, spelling = args[i], _argument_type(args[i])
            if not spelling:
                continue
            options = []
            consted = []
            overflowed = False
            for one, (signature, _) in zip(self.candidates, self.signatures, strict=True):
                if one not in selected:
                    continue
                params = _arguments(signature)
                index = i - (len(one[4]) - len(params))
                if not 0 <= index < len(params):
                    continue
                target = _normal_signature(params[index])
                if (
                    type(value) is int
                    and not (-(2**31) <= value < 2**31)
                    and target.removeprefix("const") in ("int", "signedint", "int&")
                ):
                    overflowed = True
                    continue
                rank = _spelling_rank(target, spelling)
                if rank == _EXACT:
                    options.append(one)
                elif rank == _DROPPING_CONST:
                    consted.append(one)
            if options:
                selected = options
            elif consted:
                selected = consted
            elif overflowed:
                kept = [
                    one for one, (sig, _) in zip(self.candidates, self.signatures, strict=True)
                    if one in selected and not _is_int32_param(sig, one, i)
                ]
                if not kept:
                    raise TypeError(f"{self.name}: integer argument out of 32-bit int range")
                selected = kept
            elif getattr(type(value), "_cxx_null_", False):
                selected = [
                    one for one in selected
                    if i < len(one[3]) and one[3][i] is None
                ]
                if not selected:
                    raise TypeError("A null pointer cannot bind to a C++ reference.")
        return selected


#: PEP 3118 formats retain distinctions such as long and long long on LP64 targets.
_BUFFER_TYPES = dict(zip("?bBhHiIlLqQfd", (
    "bool", "signedchar", "unsignedchar", "short", "unsignedshort", "int", "unsignedint",
    "long", "unsignedlong", "longlong", "unsignedlonglong", "float", "double",
), strict=True))


def _is_int32_param(signature: str, candidate: Candidate, pos: int) -> bool:
    params = _arguments(signature)
    index = pos - (len(candidate[4]) - len(params))
    if 0 <= index < len(params):
        normal = _normal_signature(params[index]).removeprefix("const")
        return normal in ("int", "signedint", "int&")
    return False


def _as_set(value: Any) -> Overloaded | None:
    if isinstance(value, FunctionType):
        value = getattr(getattr(value, "__overload__", None), "__self__", None)
    return value if isinstance(value, Overloaded) and value.signatures else None


def _functor(value: Any) -> bool:
    return callable(value) and hasattr(type(value), "_cxx_layout_")


def _argument_type(value: Any) -> str:
    if type(value) is bool:
        return "bool"
    if type(value) is int:
        return "int"
    if isinstance(value, (str, bytes)):
        return "char*"
    if isinstance(value, (NumericArray, memoryview, np.ndarray)):
        try:
            fmt = memoryview(value).format.lstrip("@=")
        except (ValueError, TypeError):
            return ""
        return _BUFFER_TYPES[fmt] + "*" if fmt in _BUFFER_TYPES else ""
    if isinstance(value, Cell) and value.ctype:
        return _normal_signature(value.ctype) + "*"
    if isinstance(value, NullPointer):
        # A parameter's own spelling is normalised - no ``std::``, no spaces - so a null's must
        # be too, or ``const MyClass4 *`` would answer no parameter spelled ``constMyClass4*``.
        return _normal_signature(value.cxx_name)
    if getattr(type(value), "_cxx_null_", False):
        return _class_name(type(value)) + "*"
    return ""


#: The parameter is spelled the argument's own type.
_EXACT = 0
#: The parameter is the argument's type only once its leading ``const`` is dropped.
_DROPPING_CONST = 1
#: The parameter names some other type than the argument's.
_ELSEWHERE = 2


def _spelling_rank(target: str, spelling: str) -> int:
    """How near a parameter's spelling is to the type of the argument it would be given.

    ``g(MyClass4 *)`` and ``g(const MyClass4 *)`` are both viable for a ``MyClass4 *``, and C++
    calls the first: qualifying a pointer is a conversion, so only a parameter that already *is*
    ``MyClass4 *`` is an exact match. A ``str`` argument, spelled ``char *``, still reaches a
    ``const char *`` parameter, since no overload spells it otherwise - so the const is dropped
    only when nothing matches with it.
    """
    if target == spelling or (
        target.endswith("*") and spelling.endswith("*") and _same_name(spelling[:-1], target[:-1])
    ):
        return _EXACT
    without_const = target.removeprefix("const")
    if without_const != target and _spelling_rank(without_const, spelling) == _EXACT:
        return _DROPPING_CONST
    return _ELSEWHERE


def _pointers_first(args: tuple[Any, ...]) -> tuple[int, ...]:
    """The arguments to narrow an overload set by, an argument that is a pointer first.

    A ``0`` is both an ``int`` and C++'s null pointer constant, so ``a(0, &i)`` fits both
    ``a(int, int)`` and ``a(int *, int *)`` while ``&i`` fits only the second: narrowing by the
    number would choose ``a(int, int)`` for an argument that is already an address. The
    pointer is asked first, since it is the argument that says which overload the call is.
    """
    spellings = [_argument_type(value) for value in args]
    pointers = [i for i, spelling in enumerate(spellings) if spelling.endswith("*")]
    numbers = [i for i, spelling in enumerate(spellings) if spelling and not spelling.endswith("*")]
    return (*pointers, *numbers)


def _accepts(one: Candidate, args: tuple[Any, ...]) -> bool:
    """Does every argument fit the kind its parameter is?"""
    return all(_fits(value, kind) for value, kind in zip(args, one[3], strict=False))


def _ranked(fitting: list[Candidate], args: tuple[Any, ...]) -> Candidate | None:
    """The first candidate whose declared types match - exactly, then by shape.

    Several can share a shape - ``unordered_set<T>`` and ``unordered_set<vector<T>>``
    both take a set of vectors - and C++ orders templates that both fit by partial
    ordering: the one that pins more of the structure is the more specialized, and it
    is the one the call goes to, as it is the one C++'s own choice is.
    """
    exact = [one for one in fitting if _matches(args, one[4])]
    if exact:
        return exact[0]
    nearest = _nearest(fitting, args)
    if nearest is not None:
        return nearest
    shaped = [one for one in fitting if _shaped(args, one[4])]
    if shaped:
        return max(shaped, key=_pins)
    # No candidate's declared type is the argument's at all: what is left is the overload that
    # asked for the most - ``fill(std::string &)`` over ``fill(T &)`` - and never merely the
    # first that fits, which may be a template written for something else entirely.
    return max(fitting, key=_concretely, default=None)


def _nearest(fitting: list[Candidate], args: tuple[Any, ...]) -> Candidate | None:
    """The candidate whose parameters are the arguments' nearest base classes, if one's are."""
    steps = [(_steps(args, one[4]), one) for one in fitting]
    reached = [(far, one) for far, one in steps if far is not None]
    return min(reached, key=lambda each: each[0])[1] if reached else None


def _steps(args: tuple[Any, ...], declared: tuple[str | None, ...]) -> int | None:
    """How many classes up the arguments' bases the declared types are, or ``None`` where one
    is not a base of its argument's class, or none is named."""
    far = None
    for value, wanted in zip(args, declared, strict=False):
        if wanted is None or value is None:  # a null pointer is one to any class
            continue
        bases = _converts_to(value)
        distance = next((i for i, base in enumerate(bases) if _same_name(base, wanted)), None)
        if distance is None:
            return None
        far = (far or 0) + distance
    return far


def _same_name(actual: str, declared: str) -> bool:
    """An unqualified type in a namespace can have a qualified name once exported."""
    return actual == declared or (declared.isidentifier() and actual.endswith("::" + declared))


def _converts_to(value: Any) -> list[str]:
    """The classes a pointer to ``value`` converts to, its own first. An array of pointers is
    of its own class only: ``TH2 **`` is no ``TH1 **``."""
    if isinstance(value, NullPointer):
        return [value.cxx_name]
    if isinstance(value, ObjectArray):
        return [cpp_name_of(value)]
    return [_class_name(base) for base in type(value).__mro__]


def _class_name(kind: type) -> str:
    """The C++ name of a class: the one it was given, or its own."""
    return _spaceless(str(getattr(kind, "__cpp_name__", None) or kind.__name__))


def _pins(one: Candidate) -> int:
    """How much of the arguments' structure a candidate's declared patterns pin - a count
    of the templates they write out, so an ``unordered_set<vector<T>>`` outranks the
    ``unordered_set<T>`` it is more specialized than."""
    return sum(spelled.count("<") for spelled in one[4] if spelled is not None)


def _concretely(one: Candidate) -> int:
    """How many of a candidate's parameters are a kind named outright - ``str``, ``REAL`` -
    rather than a marker taking any object at all.

    Two candidates can fit an argument without either being its declared type - a ``str``, a
    number, a pair's half - and C++ then calls the one that asked for the more: ``fill(string
    &, UInt_t)`` over ``template <class T> fill(T &, UInt_t)``, whichever the translation
    listed first.
    """
    return sum(1 for kind in one[3] if kind is not None and not isinstance(kind, _ObjectKind))


def _first(candidates: list[Candidate]) -> Candidate | None:
    return candidates[0] if candidates else None


def _held_value(held: Any) -> Any:
    """What a cell, an attribute reference or an element reference holds.

    A reference into an empty ``std::string`` - one nothing has filled yet - has no value to
    read, and what it is a reference *to* is a character, which is what its container holds.
    Ranking an overload by the value cannot ask for one that is not there yet.
    """
    try:
        return held.value
    except (IndexError, TypeError):
        return "" if isinstance(getattr(held, "container", None), str) else None


def _fits(value: Any, kind: Any) -> bool:
    """Does ``value`` fit the kind its parameter is?

    A cell, a reference at an attribute, or a pointer at an element, is handed over where C++
    passes a reference: what the dispatcher ranks is the number it holds, since
    ``rollover(ev, value)`` of a ``T &`` argument is the same call whether the cell holds a
    ``float`` or an ``int`` - and only the candidate taking that number is the one C++ chooses.
    A string class of the active dialect's - ROOT's ``TString`` - converts to the string a
    parameter takes, as C++ does by the class's own operator, and fits it so.
    """
    if isinstance(value, NullPointer):
        return kind is None or isinstance(kind, _ObjectKind)
    if is_holding(value):
        value = _held_value(value)
    if kind is None or isinstance(value, kind):
        return True
    if kind is str:
        from ..dialect import active

        # pycxx's own ``std::string`` holds text a ``str`` parameter takes, and a dialect's
        # string class - ROOT's ``TString`` - converts to it by its own operator.
        named = _class_name(type(value))
        return named == "string" or named in active().string_classes
    return False


def _matches(args: tuple[Any, ...], declared: tuple[str | None, ...]) -> bool:
    """Is every argument the C++ type its own parameter is declared with?

    A parameter declared with no type the translation knows - a number, a string, a
    type it could not name - is no barrier and no promise, so a candidate is exact
    only where every object parameter it has matches and at least one was named.
    """
    return _agrees(args, declared, exact=True)


def _shaped(args: tuple[Any, ...], declared: tuple[str | None, ...]) -> bool:
    """Is every argument the *shape* its parameter asks for - ``map<string,int>`` for a
    parameter declared ``map<key,value>``, which is the deduction C++ makes for a
    function template. Weaker than :func:`_matches`, so it is tried after it."""
    return _agrees(args, declared, exact=False)


def _agrees(args: tuple[Any, ...], declared: tuple[str | None, ...], *, exact: bool) -> bool:
    named = False
    for value, wanted in zip(args, declared, strict=False):
        if wanted is None:
            continue
        named = True
        mine = cpp_name_of(value)
        aliases = getattr(type(value), "__cpp_aliases__", ())
        if any(
            _same_name(one, wanted) or (not exact and _same_shape(one, wanted))
            for one in (mine, *(_spaceless(str(alias)) for alias in aliases))
        ):
            continue
        return False
    return named


def _same_shape(mine: str, wanted: str) -> bool:
    """Are two C++ types the same template with the same number of arguments - the spare
    trailing parameters of the declared one excepted?

    A real ``std::vector<T>`` is a ``std::vector<T, std::allocator<T>>``, so a pattern
    declared ``vector<T, ALLOCATOR>`` meets an argument one slot short here, this kit's
    containers being built with one argument: the slot a real container carries is no part
    of the shape, and only a bare parameter name can be spare - a type written out is a
    slot the argument must carry.  The same rule the translator's deduction applies where
    it knows the types, for the calls it could not and this dispatcher answers.

    An argument written out as a template of its own - ``vector<T>`` of a
    ``unordered_set<vector<T>>`` - meets only an argument of that template, as a deduction
    that could not bind it would refuse the candidate: a set of histograms is a set of
    vectors' overload's to refuse, which is what leaves the more specialized one the call.
    """
    head, opened, rest = mine.partition("<")
    other, other_opened, other_rest = wanted.partition("<")
    if not opened or not other_opened or head != other:
        return False
    have = _arguments(rest[:-1])
    asked = _arguments(other_rest[:-1])
    if len(asked) != len(have):
        # The pattern's spare trailing parameters - a bare name - are the slots a real
        # container's defaults fill; any other count no C++ type can meet.
        return len(asked) > len(have) and all(_bare(one) for one in asked[len(have) :])
    return all(_drew(one, other_one) for one, other_one in zip(have, asked, strict=True))


def _drew(have: str, asked: str) -> bool:
    """Does one argument of the value meet the one the pattern asks for?  A bare parameter
    name binds anything; a template written out meets only an argument of the same
    template, its own arguments bound the same way, as C++'s deduction does."""
    if not asked.partition("<")[1]:
        return True  # a parameter name, or a type the exact tier matched
    return bool(have.partition("<")[1]) and _same_shape(have, asked)


def _bare(one: str) -> bool:
    """Is this template argument a bare parameter name - ``ALLOCATOR``, ``T`` - rather
    than a type written out?  ``3`` and ``unsigned int`` are types and sizes, not names."""
    return one.isidentifier()


def _arguments(inside: str) -> list[str]:
    """A template argument list split at its own commas, so ``map<string,pair<int,int>>``
    is two arguments and not three."""
    found, depth, start = [], 0, 0
    for place, letter in enumerate(inside):
        depth += (letter == "<") - (letter == ">")
        if letter == "," and depth == 0:
            found.append(inside[start:place])
            start = place + 1
    return [*found, inside[start:]] if inside.strip() else []


def cpp_name_of(value: Any) -> str:
    """The C++ type a value says it is: a container names its element type, a program's
    class names itself in the layout the translation wrote on it, a library object that
    knows its own class - every ROOT object's ``ClassName()`` - says that name, and nothing
    else has a name of its own - a number, a string and a null pointer are read by kind
    alone."""
    if isinstance(value, ObjectArray):  # an array of pointers is named by what they are to
        return _spaceless(getattr(value, "ctype", "")).rstrip("*")
    given = getattr(type(value), "__cpp_name__", None)
    if given:
        return _spaceless(str(given))
    classname = getattr(value, "ClassName", None)
    if callable(classname):
        return _spaceless(str(classname()))
    layout = getattr(type(value), "_cxx_layout_", None)
    return _spaceless(layout[0]) if layout else ""


def _spaceless(typename: str) -> str:
    """A C++ type written the way two sides of a comparison can agree on: C++ allows a
    space before a closing angle bracket where this kit's own spelling has none."""
    return "".join(typename.split())


def dynamic_cast(kind: Any, obj: Any) -> Any:
    """``dynamic_cast<T*>(p)``: ``p`` if it is a ``T``, ``None`` if it is not."""
    if isinstance(kind, type) and not isinstance(obj, kind):
        return None
    return obj


def set_item(container: Any, key: Any, value: Any) -> Any:
    """``a[i] = v`` where C++ uses its value: stores it and gives it back."""
    container[key] = value
    return value


def set_attr(obj: Any, name: str, value: Any) -> Any:
    """``o.x = v`` where C++ uses its value."""
    setattr(obj, name, value)
    return value


class Pair:
    """``std::pair``: ``first`` and ``second``, and unpacking as two."""

    __slots__ = ("first", "second")
    #: Where each member starts, as a ``pair<int,double>`` is laid out: ``first`` at the
    #: start, ``second`` aligned beside it. The one table both sides of a member offset
    #: read - ``TDataMember::GetOffset`` answers it and ``byte_offset`` steps by it - so a
    #: program writing a pair through its member's offset and the reader of that member
    #: agree. Every pair value is of this class, whatever its two types are.
    _cxx_offsets_: ClassVar[dict[str, int]] = {"first": 0, "second": 8}

    def __init__(self, first: Any = None, second: Any = None) -> None:
        self.first = first
        self.second = second

    def __iter__(self) -> Iterator[Any]:
        return iter((self.first, self.second))

    def assign(self, value: Any) -> None:
        """``p = {a, b}`` and ``p = q``: the two members filled, as C++'s ``operator=`` fills
        them. A pair is an object, so a reference or a pointer names the one pair that a
        store fills rather than a name Python could rebind."""
        self.first, self.second = value

    def __repr__(self) -> str:
        return f"Pair({self.first!r}, {self.second!r})"
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Pair) and tuple(self) == tuple(other)

    def __lt__(self, other: Pair) -> bool:
        return tuple(self) < tuple(other)

    __hash__ = None  # type: ignore[assignment]


def iterate(container: Any) -> Iterable[Any]:
    """What a range-for over ``container`` visits: a map's entries as pairs, anything's items."""
    items = getattr(container, "items", None)
    if callable(items) and not isinstance(container, np.ndarray):
        return [Pair(key, value) for key, value in items()]
    python = hasattr(type(container), "__iter__")  # a library container: Python iterates it
    if python or hasattr(container, "_deref") or not hasattr(type(container), "begin"):
        return container  # type: ignore[no-any-return]
    return _walked(container)


def _walked(container: Any) -> Iterator[Any]:
    """A range-for over a class of the macro's own with ``begin()`` and ``end()``.

    Its iterators are the macro's too: ``*it`` is their ``_deref``, ``++it``
    their ``_preinc``, and ``it != end`` their ``__ne__``, as C++ calls them.
    """
    it, end = container.begin(), container.end()
    while it != end:
        yield it._deref()
        it._preinc()


def sort_range(
    container: Any, start: int, stop: Any, less: Callable[..., Any] | None = None
) -> Any:
    """``std::sort(begin, end[, less])`` over ``container[start:stop]``, in place.

    A ``std::string`` is Python's ``str``, which no write reaches in place, so the
    sorted text is given back for the variable to keep instead.
    """
    end = len(container) if stop is None else int(stop)
    values = list(container[start:end])
    if less is None:
        values.sort()
    else:
        import functools

        values.sort(key=functools.cmp_to_key(_comparison(less)))
    if isinstance(container, str):
        return container[:start] + "".join(values) + container[end:]
    container[start:end] = values
    return container


def replace_range(
    container: Any, start: int, stop: Any, old: Any, new: Any
) -> None:
    """``std::replace(begin, end, old, new)`` over ``container[start:stop]``, in place.

    Every element equal to ``old`` becomes ``new``, as the algorithm's loop does; a
    ``std::string`` cannot be written where it lies, so the translator hands that one back
    to its variable instead of coming here.
    """
    end = len(container) if stop is None else int(stop)
    for index in range(int(start), end):
        if container[index] == old:
            container[index] = new


def iota_range(container: Any, start: int, stop: Any, first: Any) -> None:
    """``std::iota(begin, end, value)`` over ``container[start:stop]``, in place."""
    end = len(container) if stop is None else int(stop)
    for index, value in zip(range(int(start), end), _counting(first), strict=False):
        container[index] = value


def _counting(first: Any) -> Iterator[Any]:
    """``first, first + 1, first + 2`` ... one at a time, as far as they are asked for."""
    value = first
    while True:
        yield value
        value = value + 1


def accumulate_op(
    values: Iterable[Any], first: Any, operation: Callable[[Any, Any], Any]
) -> Any:
    """``std::accumulate(begin, end, init, op)``: ``op`` folded left over the range."""
    total = first
    for value in values:
        total = operation(total, value)
    return total


def _comparison(less: Callable[..., Any]) -> Callable[[Any, Any], int]:
    """A C++ "less than" predicate as the three-way comparison Python's sort takes."""

    def compare(a: Any, b: Any) -> int:
        if less(a, b):
            return -1
        return 1 if less(b, a) else 0

    return compare


def sorted_range(
    container: Any, start: int, stop: Any, less: Callable[..., Any] | None = None
) -> bool:
    """``std::is_sorted(begin, end[, less])`` over ``container[start:stop]``.

    C++ answers whether no element is less than the one before it, which is a weaker question
    than "is it in ascending order" for a comparator that is not a strict weak ordering: an
    unordered comparator answers true, and C++ answers the same. ``less`` is a C++ predicate
    (``less(a, b)``), so the comparison is ``not less(later, earlier)``.
    """
    end = len(container) if stop is None else int(stop)
    values = list(container[start:end])
    if less is None:
        return all(not (later < earlier) for earlier, later in itertools.pairwise(values))
    return all(not less(later, earlier) for earlier, later in itertools.pairwise(values))


def reverse_range(container: Any, start: int, stop: Any) -> Any:
    """``std::reverse(begin, end)``, in place - and given back, as :func:`sort_range` is,
    since a ``std::string`` is Python's ``str`` and no write reaches one in place."""
    end = len(container) if stop is None else int(stop)
    values = list(container[start:end])[::-1]
    if isinstance(container, str):
        return container[:start] + "".join(values) + container[end:]
    container[start:end] = values
    return container


def equal_ranges(
    first: Any, start: int, stop: Any, other: Any, begin: int,
    equal: Callable[[Any, Any], bool] | None = None,
) -> bool:
    """``std::equal(first1, last1, first2[, pred])``: the two ranges element by element.

    The first range says how many elements there are; the second is read from ``begin`` for
    that many, as C++ does - `std::equal` never asks where the second range ends.
    """
    end = len(first) if stop is None else int(stop)
    count = end - int(start)
    left, right = list(first[start:end]), list(other[begin : begin + count])
    if equal is None:
        return left == right
    return all(equal(one, two) for one, two in zip(left, right, strict=False))


class CTextArray(str):
    """A ``const char x[] = "..."``: the characters, and the array C++ made of them.

    C++ sizes an array by its extent, and the extent of a character array initialised from a
    string literal is the literal's length **and its terminating NUL** - which a Python
    ``str`` does not carry, so ``std::size(kBytes) - 1`` is one short of the bytes a file of
    that array holds. The extent is kept beside the text, and the text stays the text: it is
    what every concatenation, comparison and stream of it already was.
    """

    __slots__ = ("extent",)

    def __new__(cls, text: str, extent: int | None = None) -> CTextArray:
        made: CTextArray = super().__new__(cls, text)
        made.extent = len(text) + 1 if extent is None else int(extent)
        return made


def c_text(text: str, extent: int | None = None) -> CTextArray:
    """A character array's literal: the text, and the extent of the array it initialises."""
    return CTextArray(text, extent)


def size_of(container: Any) -> int:
    """``std::size(x)``: how many elements a container, an array or a string holds.

    An array of characters counts the NUL that ends it, since that is an element of it;
    a string counts its characters, which is what ``std::size(std::string)`` answers.
    """
    extent = getattr(container, "extent", None)
    return len(container) if extent is None else int(extent)


def generate_range(container: Any, start: int, stop: Any, generate: Callable[[], Any]) -> None:
    """``std::generate(begin, end, gen)``: a call of ``gen`` into each element, in order."""
    end = len(container) if stop is None else int(stop)
    for at in range(start, end):
        container[at] = generate()


def shuffle_range(
    container: Any, start: int, stop: Any, engine: Any = None
) -> None:
    """``std::shuffle(begin, end, g)``: each element swapped with a place from there on.

    libc++ walks the range from its start - the standard's shuffle after LWG 2701 - and
    swaps element ``i`` with the one ``i + d`` places on, ``d`` drawn from a
    ``uniform_int_distribution`` over the places left. The engine is the one the macro
    named, ``std::default_random_engine`` when it gave none, which C++ has no overload for
    but a shuffle without one plainly means.
    """
    from .random import default_random_engine, uniform_int_distribution

    spread = default_random_engine() if engine is None else engine
    end = len(container) if stop is None else int(stop)
    for at in range(start, end - 1):
        chosen = at + int(uniform_int_distribution(0, end - 1 - at)(spread))
        if chosen != at:
            container[at], container[chosen] = container[chosen], container[at]


def next_permutation_range(container: Any, start: int, stop: Any) -> bool:
    """``std::next_permutation(begin, end)``: the next permutation in place; ``False``
    when the range was the last one, which is then rewound to its first, as C++ does."""
    end = len(container) if stop is None else int(stop)
    items = list(container[start:end])
    pivot = len(items) - 2
    while pivot >= 0 and not items[pivot] < items[pivot + 1]:
        pivot -= 1
    if pivot < 0:
        container[start:end] = items[::-1]
        return False
    successor = len(items) - 1
    while not items[pivot] < items[successor]:
        successor -= 1
    items[pivot], items[successor] = items[successor], items[pivot]
    items[pivot + 1:] = items[pivot + 1:][::-1]
    container[start:end] = items
    return True


class CppException(Exception):
    """A C++ ``throw`` of anything: the value thrown, and ``what()`` as ``std::exception`` has."""

    @classmethod
    def from_value(cls, value: Any) -> BaseException:
        """An exception derived from a translated standard exception keeps its own identity."""
        return value if isinstance(value, BaseException) else cls(value)

    def __init__(self, value: Any = None) -> None:
        super().__init__(value)
        self.value = value

    def what(self) -> str:
        what = getattr(self.value, "what", None)
        return str(what() if callable(what) else self.value)


class CppRuntimeError(RuntimeError):
    """A ``std::runtime_error`` a library throws to C++ code: caught as one, its message
    ``what()``."""

    def what(self) -> str:
        return str(self.args[0]) if self.args else ""


class CppInvalidArgument(ValueError):
    """A ``std::invalid_argument`` a library throws to C++ code: caught as one, its message
    ``what()``."""

    def what(self) -> str:
        return str(self.args[0]) if self.args else ""


def throw(value: Any = None) -> Any:
    """``throw value`` where C++ allows it as an expression, in a ``?:``."""
    if isinstance(value, BaseException):
        raise value
    raise CppException(value)


#: What a ``dict``'s ``get`` is: its own, taking a key with a default - no smart pointer's,
#: which takes nothing and is the object the pointer holds.
_OWN_GET = (dict, list, tuple, str, bytes, set, frozenset)


def pointee(pointer: Any, name: str) -> Any:
    """``p.release()`` or ``p.get()`` when the type of ``p`` was not known: the object's own
    method if it has one, else the object - which is what a smart pointer holds here.

    A record a library hands back is Python's own ``dict``, whose ``get(key, default)`` is
    nothing like the pointer's: what ``GetPtr<void>()`` answers is the object itself, and
    ``.get()`` of it is that object, as it is for anything with no ``get`` of its own.
    """
    method = getattr(pointer, name, None)
    if callable(method) and not isinstance(pointer, _OWN_GET):
        return method()
    return pointer


def preinc(ref: Any, delta: Any) -> Any:
    """``++x`` of something held by reference: add, store, give back the new value."""
    ref.value = ref.value + delta
    return ref.value


def postinc(ref: Any, delta: Any) -> Any:
    """``x++`` of something held by reference: add and store, give back the old value."""
    old = ref.value
    ref.value = old + delta
    return old


def prestep(ref: Any) -> Any:
    """``++p`` of a pointer into an array held by reference: the view one element on."""
    ref.value = ref.value[1:]
    return ref.value


def poststep(ref: Any) -> Any:
    """``p++`` of a pointer into an array held by reference: one element on, the old view
    given back - C++'s iterator over a collection walks its characters that way."""
    old = ref.value
    ref.value = old[1:]
    return old


def _operator(name: str) -> Callable[..., Any]:
    """:mod:`operator`'s function for ``name``: ``add``, or ``and_`` for ``and``."""
    found: Callable[..., Any] = getattr(operator, name, None) or getattr(operator, name + "_")
    return found


#: The operators a class converting to a number takes as that number does, by method: each
#: with how many operands it has, and whether its object is the right one (``1 + s``).
CONVERTED: dict[str, tuple[Callable[..., Any], int, bool]] = {
    **{f"__{name}__": (_operator(name), 2, False) for name in
       "add sub mul truediv floordiv mod lt le gt ge and or xor lshift rshift".split()},
    **{f"__r{name}__": (_operator(name), 2, True) for name in
       "add sub mul truediv floordiv mod and or xor".split()},
    "__neg__": (operator.neg, 1, False),
    "__pos__": (operator.pos, 1, False),
}


def _number(obj: Any) -> Any:
    """The number a convertible object is: by the conversion its class itself has."""
    return getattr(obj, type(obj)._cxx_number_)()


def convertible(cls: type) -> type:
    """A class with ``operator int()`` or ``operator double()``: in arithmetic and as a
    number, it is that number, as C++ converts it - unless it has the operator itself.
    ``==`` stays the object's: a pointer to one compares as a pointer."""
    own = _own(cls)
    integer = "__int__" in own
    cls._cxx_number_ = "__int__" if integer else "__float__"  # type: ignore[attr-defined]
    for name, method in _made(cls, integer).items():
        if name not in own or name == "__index__":
            setattr(cls, name, method)
    return cls


def _own(cls: type) -> set[str]:
    """What a class and its bases define themselves - not what every object has."""
    return {name for klass in cls.__mro__ if klass is not object for name in vars(klass)}


def _made(cls: type, integer: bool) -> dict[str, Callable[..., Any]]:
    """The methods a convertible class is given: its other conversion, and the operators."""
    made = {"__index__": cls.__int__} if integer else {}  # type: ignore[attr-defined]
    made["__float__" if integer else "__int__"] = _as(float if integer else int)
    for name, (apply, operands, reflected) in CONVERTED.items():
        made[name] = _converted(apply, operands, reflected)
    return made


def _as(kind: type) -> Callable[[Any], Any]:
    return lambda self: kind(_number(self))


def _converted(apply: Callable[..., Any], operands: int, reflected: bool) -> Callable[..., Any]:
    """An operator of a convertible object, done on the number it is."""
    if operands == 1:
        return lambda self: apply(_number(self))
    if reflected:
        return lambda self, other: apply(_operand(other), _number(self))
    return lambda self, other: apply(_number(self), _operand(other))


def _operand(value: Any) -> Any:
    """The other side of an operation: a number, or an object converting to one."""
    return _number(value) if hasattr(type(value), "_cxx_number_") else value


class function_template:
    """A function template written once for every use, which a library - PyROOT's
    ``ROOT.f["ULong64_t"]`` - may also ask for an instance of by its arguments: that is
    the same function, as Python's values carry their own types."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function
        functools.update_wrapper(self, function)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)

    def __getitem__(self, arguments: Any) -> Callable[..., Any]:
        return self.function

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        bound = (
            self.function.__get__(instance, owner)
            if hasattr(self.function, "__get__")
            else functools.partial(self.function, instance)
        )
        return function_template(bound)


def for_each_range(
    container: Any, start: Any, stop: Any, action: Callable[[Any], Any], references: bool = True
) -> Callable[[Any], Any]:
    """``std::for_each(begin, end, f)``: ``f`` over every element in order, and ``f`` back.

    What ``f`` is handed is a **reference** to the element - an
    :class:`~.cells.ItemRef`, which reads and writes as ``.value`` - so a macro's
    ``[](int &x) { x += 1; }`` changes the container it walks, as C++'s does.
    A function the translator knows takes no such reference - ``[](const TH1F &h)``
    - is handed the element itself, with ``references`` false.
    """
    end = len(container) if stop is None else int(stop)
    for index in range(int(start), end):
        action(ItemRef(container, index) if references else container[index])
    return action


def count_if_range(container: Any, start: Any, stop: Any, predicate: Callable[[Any], Any]) -> int:
    """``std::count_if(begin, end, pred)``: how many elements ``pred`` answers true for."""
    end = len(container) if stop is None else int(stop)
    return sum(1 for index in range(int(start), end) if predicate(container[index]))


def _quantifier(
    answer: Any, container: Any, start: Any, stop: Any, predicate: Callable[[Any], Any]
) -> bool:
    """The shared shape of ``all_of``/``any_of``/``none_of``: one question of a range."""
    end = len(container) if stop is None else int(stop)
    return answer(predicate(container[index]) for index in range(int(start), end))


def all_of_range(container: Any, start: Any, stop: Any, predicate: Callable[[Any], Any]) -> bool:
    """``std::all_of(begin, end, pred)``: true when every element answers true."""
    return _quantifier(all, container, start, stop, predicate)


def any_of_range(container: Any, start: Any, stop: Any, predicate: Callable[[Any], Any]) -> bool:
    """``std::any_of(begin, end, pred)``: true when at least one element answers true."""
    return _quantifier(any, container, start, stop, predicate)


def none_of_range(container: Any, start: Any, stop: Any, predicate: Callable[[Any], Any]) -> bool:
    """``std::none_of(begin, end, pred)``: true when no element answers true."""
    return _quantifier(lambda held: not any(held), container, start, stop, predicate)


def lower_bound_range(container: Any, start: Any, stop: Any, value: Any) -> Position:
    """``std::lower_bound(begin, end, value)``: where the first element not less than
    ``value`` is - the index form ``find_range`` answers, of a range C++ requires sorted."""
    end = len(container) if stop is None else int(stop)
    for index in range(int(start), end):
        if not container[index] < value:
            return Position(container, index)
    return Position(container, end)


def upper_bound_range(container: Any, start: Any, stop: Any, value: Any) -> Position:
    """``std::upper_bound(begin, end, value)``: where the first element greater than
    ``value`` is - the index form, of the same sorted range."""
    end = len(container) if stop is None else int(stop)
    for index in range(int(start), end):
        if value < container[index]:
            return Position(container, index)
    return Position(container, end)


def binary_search_range(container: Any, start: Any, stop: Any, value: Any) -> bool:
    """``std::binary_search(begin, end, value)``: whether the sorted range holds the value."""
    end = len(container) if stop is None else int(stop)
    found = lower_bound_range(container, start, end, value)
    return found != end and not (value < container[found])


def remove_range(container: Any, start: Any, stop: Any, value: Any) -> int:
    """``std::remove(begin, end, value)``: the equals compacted away and the range's new
    length answered - the index of the end C++'s iterator is, in place as C++ compacts."""
    end = len(container) if stop is None else int(stop)
    kept = int(start)
    for index in range(int(start), end):
        if container[index] != value:
            container[kept] = container[index]
            kept += 1
    return kept


def remove_if_range(container: Any, start: Any, stop: Any, predicate: Any) -> int:
    """``std::remove_if(begin, end, pred)``: the elements ``pred`` holds of compacted away and
    the range's new length answered - in place as ``std::remove`` compacts, since the two are
    one algorithm of libc++'s with a value or a test to keep by.
    """
    end = len(container) if stop is None else int(stop)
    kept = int(start)
    for index in range(int(start), end):
        if not predicate(container[index]):
            container[kept] = container[index]
            kept += 1
    return kept


def removed_text(text: Any, test: Any) -> str:
    """``std::remove_if`` over the whole of a ``std::string``, as the text it leaves.

    A string here is Python's ``str``, which no compaction reaches in place, so the one way
    to write ``s.erase(remove_if(s.begin(), s.end(), test), s.end())`` is the string the
    idiom makes of it: the characters the test holds of taken out. ``test`` is given the
    character as C++'s ``char`` is - the number, as ``<cctype>``'s questions are asked.
    """
    return "".join(char for char in str(text) if not test(ord(char)))


def unique_range(container: Any, start: Any, stop: Any) -> int:
    """``std::unique(begin, end)``: each equal-to-its- neighbour compacted away, and the
    range's new length answered - in place, as C++'s compaction is."""
    end = len(container) if stop is None else int(stop)
    kept = int(start)
    for index in range(int(start) + 1, end):
        if container[index] != container[kept]:
            kept += 1
            container[kept] = container[index]
    return kept + 1 if end > int(start) else int(start)


def stepped_iterator(iterator: Any, count: Any = 1) -> Any:
    """``std::next(it, n)`` and ``std::prev(it, n)``: the iterator that many along - the
    stepping a container's iterator answers, of the iterators the runtime walks."""
    return iterator + int(count)


def clamp(value: Any, low: Any, high: Any) -> Any:
    """``std::clamp(v, lo, hi)``: the value itself, or the nearer of the two bounds."""
    return min(max(value, low), high)


class Position:
    """An iterator into an array or a container: the container and where it is at -
    what ``std::find`` and its kin answer, and ``std::next`` steps, in the C++ that
    dereferences the result and compares it with ``end()``.

    It compares with an integer - a spare iterator is the index past the range - and
    with another Position, by the place each is at; subtracting a Position gives the
    distance, subtracting an integer moves; and its whole value, where a number was
    wanted, is the index it is at.
    """

    __slots__ = ("container", "at")

    def __init__(self, container: Any, at: Any) -> None:
        self.container = container
        self.at = at

    def __deref__(self) -> Any:
        """``*it``: the element it is at."""
        return self.container[self.at]

    def __getitem__(self, index: int) -> Any:
        """``it[i]``: the element ``i`` past where it is, as a pointer indexes."""
        return self.container[self.at + int(index)]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Position):
            return self.container is other.container and self.at == other.at
        owner = getattr(other, "_owner", None)
        if owner is not None:
            # A container's own iterator - ``c.begin()``, ``c.end()``, and what ``++it``
            # gives - names the same place this way: the container, and the index into it.
            return self.container is owner and self.at == getattr(other, "_position", None)
        return self.at == other

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __add__(self, steps: Any) -> Any:
        return Position(self.container, self.at + int(steps))

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        if isinstance(other, Position):
            return self.at - other.at
        return Position(self.container, self.at - int(other))

    def __rsub__(self, other: Any) -> Any:
        raise TypeError("an index cannot be subtracted from a position a container holds")

    def __iadd__(self, steps: Any) -> Any:
        self.at += int(steps)
        return self

    def __isub__(self, steps: Any) -> Any:
        self.at -= int(steps)
        return self

    def __int__(self) -> int:
        return int(self.at)

    def __index__(self) -> int:
        return int(self.at)

    def __hash__(self) -> int:
        return hash(self.at)

    def __repr__(self) -> str:
        return f"<position {self.at} of {len(self.container)}>"


def find_range(container: Any, start: Any, stop: Any, value: Any) -> Position:
    """``std::find(begin, end, value)``: the iterator at the first equal element, or
    ``last`` - the container and the index, which ``*it`` reads and ``!= end()``
    compares, as C++'s iterator does."""
    end = len(container) if stop is None else int(stop)
    for index in range(int(start), end):
        if container[index] == value:
            return Position(container, index)
    return Position(container, end)


def fill_n_at(container: Any, start: Any, count: Any, value: Any) -> int:
    """``std::fill_n(first, n, value)``: ``n`` elements from ``start`` set, and the index after.

    A ``std::back_inserter`` passes ``None``, which appends each of the ``n`` elements."""
    if start is None:
        for _ in range(int(count)):
            container.push_back(value)
        return len(container)
    at = int(start)
    for index in range(at, at + int(count)):
        container[index] = value
    return at + int(count)


def fill_range(container: Any, start: Any, stop: Any, value: Any) -> None:
    """``std::fill(first, last, value)``: each element from ``start`` to ``stop`` set."""
    end = len(container) if stop is None else int(stop)
    if not filled_at_once(container, int(start), end, value):
        fill_n_at(container, start, end - int(start), value)


#: Cached subclasses for explicitly destroyed objects so live objects pay zero overhead.
_DESTROYED_CLASSES: dict[type, type] = {}


def _destroyed_call(*args: Any, **kwargs: Any) -> Any:
    raise ReferenceError("attempt to access a null-pointer")


def _destroyed_getattribute(self: Any, name: str) -> Any:
    value = object.__getattribute__(self, name)
    if not name.startswith("_") and callable(value):
        return _destroyed_call
    return value


def _destroyed_class(cls: type) -> type:
    found = _DESTROYED_CLASSES.get(cls)
    if found is None:
        found = type(
            cls.__name__,
            (cls,),
            {"__getattribute__": _destroyed_getattribute, "__module__": cls.__module__},
        )
        _DESTROYED_CLASSES[cls] = found
    return found


def _non_assoc_stub(forward: str, reverse_name: str) -> Callable[[Any, Any], Any]:
    """Raise ``NotImplementedError`` for a non-associative right-only binary operator."""

    def invoke(obj: Any, other: Any) -> Any:
        rev = getattr(type(other), reverse_name, None)
        if rev is not None:
            result = rev(other, obj)
            if result is not NotImplemented:
                return result
        raise NotImplementedError(f"{type(obj).__name__} does not implement {forward}")

    invoke._non_assoc = True  # type: ignore[attr-defined]
    return invoke


def advance(iterator: Any, count: Any) -> Any:
    """``std::advance(it, n)``: the iterator ``n`` elements along - a Position or container
    iterator moved in place, an array the pointer held advanced as the slice it now is, and a
    negative ``n`` going back, which is what a random-access iterator's does."""
    if isinstance(iterator, Position):
        iterator.at += int(count)
        return iterator
    if hasattr(iterator, "_position"):
        iterator._position = iterator._position + int(count)
        return iterator
    if hasattr(iterator, "__getitem__") and not isinstance(iterator, str):
        count = int(count)
        return iterator[count:] if count >= 0 else iterator[:count]
    raise TypeError("std::advance over an iterator this runtime cannot move")


def find_if_range(container: Any, start: Any, stop: Any, test: Any,
                  expect: bool = True) -> Position:
    """``std::find_if`` - and ``find_if_not``, its ``expect`` turned - over a range:
    the iterator at the first element the test answers for, or ``last``."""
    end = len(container) if stop is None else int(stop)
    for index in range(int(start), end):
        if bool(test(container[index])) is expect:
            return Position(container, index)
    return Position(container, end)


def extreme_range(container: Any, start: Any, stop: Any, which: str = "min") -> Position:
    """``std::min_element``/``max_element`` over a range: the iterator at the least or
    the greatest - the first of the equals, as C++'s answers."""
    end = len(container) if stop is None else int(stop)
    if int(start) >= end:
        return Position(container, end)
    pick = int(start)
    for index in range(int(start) + 1, end):
        if which == "min":
            if container[index] < container[pick]:
                pick = index
        elif container[index] > container[pick]:
            pick = index
    return Position(container, pick)


def range_length(container: Any) -> int:
    """How many positions a range holds: its length, or - for a range that only walks
    forward, as ROOT's own range objects do - the count of a walk over it, which is the
    stepping C++ makes when there is no length to subtract."""
    try:
        return len(container)
    except TypeError:
        return sum(1 for _ in container)


def distance_range(container: Any, start: Any, stop: Any) -> int:
    """``std::distance(begin, end)``: how many positions lie between two iterators."""
    end = range_length(container) if stop is None else int(stop)
    return end - int(start)


def count_range(container: Any, start: Any, stop: Any, value: Any) -> int:
    """``std::count(begin, end, value)``: how many elements equal it."""
    end = len(container) if stop is None else int(stop)
    total = 0
    for index in range(int(start), end):
        if container[index] == value:
            total += 1
    return total


def replace_if_range(container: Any, start: Any, stop: Any, test: Any, value: Any) -> None:
    """``std::replace_if(begin, end, pred, value)``: each element the predicate answers
    for, made the value."""
    end = len(container) if stop is None else int(stop)
    for index in range(int(start), end):
        if bool(test(container[index])):
            container[index] = value




def moved_in(store: Callable[[Any], Any], made: Any) -> Any:
    """``made`` given to a container's ``store``, which keeps that very object.

    A container copies what it is given, since its caller may go on changing it; nothing else
    has an object made for the call, and C++ moves it in. So for as long as ``store`` runs,
    a copy of the object is the object - of one with attributes; any other has no copy
    constructor of the program's to be spared.
    """
    own = getattr(made, "__dict__", None)
    if not isinstance(own, dict):
        return store(made)
    own["__deepcopy__"] = lambda memo: made
    try:
        return store(made)
    finally:
        del own["__deepcopy__"]


def shared_from(held: Any) -> Any:
    """One more holder of the object a ``shared_ptr`` is - the assignment a copy is,
    which the program's ``use_count`` answers.  The count starts at one, the holder
    ``make_shared`` made."""
    count = getattr(held, "_cxx_use_count", 1) + 1
    try:
        held._cxx_use_count = count
    except AttributeError:
        pass
    return held


def shared_released(held: Any) -> Any:
    """One holder fewer, as a smart pointer's scope ends - the count the remaining
    holders keep, floored at the one the holder itself is."""
    count = getattr(held, "_cxx_use_count", 1) - 1
    try:
        held._cxx_use_count = max(count, 1)
    except AttributeError:
        pass
    return held
