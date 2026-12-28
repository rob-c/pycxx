"""``ROOT.std``: the C++ standard library's containers, as PyROOT scripts use them.

    >>> from xrdroot.pyroot.stl import std
    >>> v = std.vector['float']()
    >>> v.push_back(1.5); v.push_back(2.5)
    >>> v.size(), list(v)
    (2, [1.5, 2.5])
    >>> std.vector('double')(3, 0.5).data()
    array([0.5, 0.5, 0.5])

A PyROOT script makes a ``std::vector<float>`` as ``ROOT.std.vector['float']()``
or ``ROOT.std.vector('float')()`` - both spellings give the same class, one per
element type - and hands it to ``TTree::Branch`` or ``SetBranchAddress``,
which read it and fill it in place. That is what these are for, so the
numbers are kept in a NumPy array that grows as C++'s does, and ``data()`` is
a view of them rather than a copy.

The spelling a C++ macro is translated to is exactly this one: ``std::vector<float>
v;`` becomes ``v = std.vector['float']()``, ``std::vector<std::vector<int>>`` is
``std.vector['std::vector<int>']``, ``std::map<std::string, int>`` is
``std.map['std::string', 'int']`` and ``std::pair<int, double>(1, 2.)`` is
``std.pair['int', 'double'](1, 2.)``. An element type may be spelled as C++
does (``'float'``, ``'unsigned int'``, ``'std::string'``), as ROOT does
(``'Float_t'``, ``'Long64_t'``), as a Python type (``float`` is ``double``,
``int`` is ``int``) or as one of these classes (``std.string``,
``std.vector['int']``). A vector of numbers is the fast kind; a vector of
anything else - strings, vectors - keeps its elements in a list.

What is not here - ``std.deque``, ``std.cout`` and the rest - is refused by
name, as the rest of ``xrdroot.pyroot`` refuses what it does not have.
"""

from __future__ import annotations

import copy
import functools
import operator
import re
import sys
from collections.abc import Callable as Callable
from collections.abc import Iterable as Iterable
from collections.abc import Iterator as Iterator
from collections.abc import Mapping as Mapping
from collections.abc import Sequence as Sequence
from typing import Any as Any
from typing import ClassVar as ClassVar
from typing import cast as cast

import numpy as np

from pycxx.platform import active as _platform_active

from . import bitset as _bitset
from . import cells as _cells
from . import filesystem as _filesystem
from . import istreams as _istreams
from . import random as _random
from . import references as _references
from . import span as _span
from . import stdlib as _stdlib
from . import streams as _streams
from . import threads as _threads
from . import typeinfo as _typeinfo
from .objects import advance as advance
from .vectorassign import register as _register_vector_assignment
from .vectorvalue import assigned as _assign_vector_value
from .vectorvalue import converted as _vector_value
from .vectorvalue import native as _native_vector_value
from .vectorvalue import numeric_input as _numeric_vector_input
from .vectorvalue import register as _register_vector_value

__all__ = ["reinterpreted", "std"]

#: Exact native NumPy storage; subclasses keep their indexing and item hooks.
_ARRAY_TYPE = np.ndarray

#: What ``find`` gives back when there is nothing to find: ``std::string::npos``.
NPOS = 2**64 - 1

#: Standard C++ numeric names and their NumPy storage, as the platform in force has them -
#: :mod:`pycxx.platform` is the authority, and a switch rewrites this table in place, so a
#: container built after it stores its elements at the new platform's widths. On the
#: reference platform a ``long`` is 64 bits; the fixed-width aliases are their widths on
#: every platform, as they are spelled to be.
NUMBERS: dict[str, str] = _platform_active().storages()

#: The C++ name each NumPy type is printed with, as ROOT prints a vector's class.
CPP_NAMES: dict[str, str] = {
    "float32": "float",
    "float64": "double",
    "int8": "char",
    "uint8": "unsigned char",
    "int16": "short",
    "uint16": "unsigned short",
    "int32": "int",
    "uint32": "unsigned int",
    "int64": "long",
    "uint64": "unsigned long",
    "bool": "bool",
}

#: Canonical numeric names avoid rebuilding NumPy dtype descriptions per event.
_DTYPE_NAMES = {np.dtype(name).num: name for name in CPP_NAMES}

#: These numeric dtype classes have no user-defined template conversion.
_DTYPE_CLASSES = tuple(type(np.dtype(name)) for name in CPP_NAMES)
_DTYPE_META = type(_DTYPE_CLASSES[0])


def _numeric_dtype(value: Any) -> bool:
    kind = type(value)
    return type(kind) is _DTYPE_META and kind in _DTYPE_CLASSES


def _canonical(kind: Any) -> Any:
    """The one dtype a C++ number type's class is built with: native byte order, no metadata.

    A specialization is cached by its C++ name, which a big-endian or annotated dtype shares
    with the plain one, so building from whichever dtype came first would hand that one's
    byte order to every later ``vector<unsigned long>``."""
    if not isinstance(kind, np.dtype):
        return kind
    name = _DTYPE_NAMES.get(kind.num, kind.name)
    return np.dtype(name) if name in CPP_NAMES else kind

#: What a Python type given as an element type stands for, as cppyy takes it.
PYTHON_TYPES: dict[type, str] = {float: "float64", int: "int32", bool: "bool"}

#: The names a string is spelled with - a C string's too, which cppyy hands back as a ``str``.
STRINGS: tuple[str, ...] = ("string", "std::string", "const char*", "const char *", "char*")
#: The C string's among them.
CHAR_POINTERS = STRINGS[2:]

#: Additional names are supplied by callers, never discovered through ROOT imports.
TYPE_ALIASES: dict[str, str] = {}
#: A higher layer can resolve opaque names when it explicitly installs its adapter.
TYPE_RESOLVER: Callable[[str], type | None] | None = None


def set_type_resolver(resolver: Callable[[str], type | None] | None) -> None:
    """A caller resolves its opaque element classes without an upward runtime import."""
    global TYPE_RESOLVER
    TYPE_RESOLVER = resolver


#: Resolvers of layers above the one that installed :data:`TYPE_RESOLVER`, asked first and
#: in the order they were installed: an interpreter's classes are not the library's, and it
#: is loaded after the library installs the resolver that walks the library's names.
ABOVE_RESOLVERS: list[Callable[[str], type | None]] = []


def extend_type_resolver(resolver: Callable[[str], type | None]) -> None:
    """One more resolver, asked before the one the library installed.

    ``xrdroot.pyroot`` installs the resolver that walks ROOT's names, and the interpreter
    above it declares classes of its own - ``ROOT::TestSupport::FileRaii`` is a name of a
    unit test's environment and no class of the library - so a container of one of those is
    typed only when the interpreter's resolver is asked too. The two are kept apart rather
    than chained into one callable so that the order the two layers are imported in cannot
    lose either of them.
    """
    if resolver not in ABOVE_RESOLVERS:
        ABOVE_RESOLVERS.insert(0, resolver)


def resolved_type(name: str) -> type | None:
    """The class a declared element type names, asked of every resolver in turn."""
    for resolver in (*ABOVE_RESOLVERS, *([TYPE_RESOLVER] if TYPE_RESOLVER is not None else [])):
        found = resolver(name)
        if found is not None:
            return found
    return None


def _spelled(name: str) -> str:
    """A C++ type name with its ``std::`` and spare spaces taken out."""
    text = " ".join(name.replace("std::", "").split())
    return re.sub(r"\s*([<>,])\s*", r"\1", text)


def _split_arguments(text: str) -> list[str]:
    """The template arguments inside ``<...>``, split at the commas outside any brackets."""
    parts, depth, start = [], 0, 0
    for at, char in enumerate(text):
        depth += (char == "<") - (char == ">")
        if char == "," and depth == 0:
            parts.append(text[start:at])
            start = at + 1
    parts.append(text[start:])
    return [part.strip() for part in parts]


#: The classes standing for element types kept as they are given: ``TH1F*``, ``Interval*``.
_OPAQUE: dict[str, type] = {}

#: The smart pointers, whose elements are the objects they point to - ``None`` until set.
SMART_POINTERS = frozenset({"unique_ptr", "shared_ptr"})


def _opaque(text: str) -> type:
    """An element type that is neither a number, a string nor a container: kept as given.

    A ``std::vector<TMVA::Interval*>`` holds whatever objects are pushed into
    it - the pointers C++ would hold are the objects themselves here.
    """
    made = _OPAQUE.get(text)
    if made is None:
        members = {"__cpp_name__": text, "opaque": True, "emplaced": _emplaced(text)}
        made = type(text, (), members)
        _OPAQUE[text] = made
    return made


def _emplaced(text: str) -> Any:
    """The class ``emplace_back`` makes an element of, for the one kind a vector must make:
    ``std::thread``, started from the function it is given."""
    if text != "thread":
        return None
    from .threads import thread

    return thread


def _resolved_class(element: Any) -> Any:
    """Resolve a declared opaque element through the callers' explicitly supplied adapters."""
    if not getattr(element, "opaque", False):
        return None
    # A host may reload its dictionaries between calls, replacing this class.
    return resolved_type(str(element.__cpp_name__))


def _templated(text: str) -> Any:
    """A type with template arguments: ``vector<float>``, ``map<string,int>``, ``pair<...>``."""
    outer, _, inner = text.partition("<")
    if (not inner and re.fullmatch(r"[A-Za-z_][\w:]*\s*\**", text)) or outer in SMART_POINTERS:
        return _opaque(text)
    # A pointer to a template specialisation has its star after the closing bracket.
    if inner.endswith(">*") and text.count("<") == text.count(">"):
        return _opaque(text)
    if not inner.endswith(">"):
        return _undeclared(text)
    if outer == "array":
        return _array_type(_split_arguments(inner[:-1]))
    if outer == "tuple":
        kinds = tuple(element_type(each) for each in _split_arguments(inner[:-1]))
        return _tuple_class(kinds, f"tuple<{','.join(map(cpp_name, kinds))}>")
    maker = TEMPLATES.get(outer)
    return maker[tuple(_split_arguments(inner[:-1]))] if maker is not None else _undeclared(text)


def _undeclared(text: str) -> Any:
    """The class a library declared under the C++ name ``text``, or the refusal that none did."""
    declared = TYPE_RESOLVER(text) if TYPE_RESOLVER is not None else None
    if declared is not None:
        return declared  # a class template a library declared, as C++ names it
    raise TypeError(
        f"{text!r} is not a type the std stand-ins know; they have vector, map and pair "
        f"of numbers, strings and one another"
    )


def _arrayed(kind: Any) -> type:
    """The class a ``std::array`` of ``kind`` is: the vector class of its element type.

    ``std::array`` never grows, which the macro leaves to the code that fills it, so a
    ``std::array<int,3>`` is a ``std::vector<int>`` of three: that is the class a
    declaration's ``std.array['int', 3]()`` makes, and the one a
    ``std::vector<std::array<int,3>>`` holds its elements as.
    """
    return cast(type, TEMPLATES["vector"][kind])


def _array_type(arguments: list[str]) -> Any:
    """``std::array<int,3>`` as an element type: the vector of three ints that it is.

    The second template argument is the size, not a type, so it is not something
    :func:`element_type` can resolve; only the element type is resolved here, and
    the size is what the declaration in the macro already gives its ``std.array``.
    """
    if len(arguments) != 2 or not arguments[1].isdigit():
        raise TypeError(
            f"std::array takes an element type and a size, and {', '.join(arguments)} is not that"
        )
    return _arrayed(element_type(arguments[0]))


def class_for(typename: str) -> type | None:
    """The class a C++ container's name is - ``vector<int>``, ``map<string,int>`` - or ``None``
    for a name the stand-ins have no container for.

    A file names a collection it holds as its own class, so a reader given a key called
    ``vector<int>`` has to make the very class a macro's ``std::vector<int>`` is, which is what
    :data:`TEMPLATES` builds. A name of another shape - a ROOT class, a class a macro declared -
    is no container here, and ``None`` lets the caller refuse it in its own words.
    """
    text = "".join(typename.split()).replace("std::", "")
    try:
        found = _templated(text)
    except TypeError:
        return None
    return found if isinstance(found, type) else None


def is_container_class(typename: str) -> bool:
    """Does ``typename`` name one of the standard containers - not a class merely standing
    beside them among the stand-ins?

    A branch of a container is read into the container's own address, and a ROOT class that
    happens to be registered among the stand-ins - ``TLorentzVector`` - is still an
    object, read whole.
    """
    found = class_for(typename)
    return found is not None and issubclass(found, _Container)


def element_spelling(typename: str) -> str | None:
    """The one type parameter of a container that holds a single kind of element - ``double``
    for ``vector<double>``, for ``list<double>``, for a set - or ``None`` for anything else.

    A branch's record names the container it holds, so what one item holds is taken back out
    of the name - as spelled, with the spacing the name carries, which is what a reader of a
    four-vector's ``LorentzVector<PxPyPzE4D<double> >`` looks its class up by. The question
    is the name's shape alone: the elements may be a class no stand-in knows, and the name
    still names what they are. A container whose elements are two-typed - a map, a pair -
    has no one spelling to give, and a wrapper with a type parameter holds nothing to
    iterate, so neither answers.
    """
    if "<" not in typename or not typename.endswith(">"):
        return None
    head = typename.split("<", 1)[0].replace("std::", "")
    if head not in _CONTAINER_HEADS or TEMPLATES[head]._arity != 1:
        return None
    inner = typename[typename.index("<") + 1 : -1]
    return inner or None


def element_type(given: Any) -> Any:
    """What an element type is: a NumPy dtype for a number, or a class for anything else.

    A string's element type is :class:`string`; a vector's, map's or pair's is
    its class, so a ``vector<vector<int>>`` holds ``vector<int>`` objects.
    """
    if isinstance(given, type):
        return _class_type(given)
    if isinstance(given, np.dtype):
        return given
    if not isinstance(given, str):
        raise TypeError(f"{given!r} is not a type an STL container can hold")
    text = _spelled(given)
    text = TYPE_ALIASES.get(text, text)
    if text in NUMBERS:
        return np.dtype(NUMBERS[text])
    if text in STRINGS:
        return _CharPointer if text in CHAR_POINTERS else string
    return _templated(text)


def _class_type(given: type) -> Any:
    """An element type given as a class: a Python or NumPy number, a string, a container."""
    if given in PYTHON_TYPES:
        return np.dtype(PYTHON_TYPES[given])
    if issubclass(given, np.generic):
        return np.dtype(given)
    if _OPAQUE.get(given.__name__) is given:
        return given
    if issubclass(given, (string, _CharPointer, _Container, _span.span)):
        return given
    if issubclass(given, str):
        return string
    if hasattr(given, "_cxx_layout_"):  # a class the program declared, by the name it has there
        return element_type(cpp_name(given))
    raise TypeError(f"{given.__name__} is not a type an STL container can hold")


def cpp_name(kind: Any) -> str:
    """How C++ spells an element type: ``float``, ``string``, ``vector<int>`` - and a class a
    translation declared by the name its own layout carries."""
    if isinstance(kind, np.dtype):
        name = _DTYPE_NAMES.get(kind.num)
        return CPP_NAMES[name if name is not None else kind.name]
    spelled = getattr(kind, "__cpp_name__", None)
    if spelled is None:
        layout = getattr(kind, "_cxx_layout_", None)
        spelled = layout[0] if layout is not None else kind.__name__
    return str(spelled)


def _converted(kind: Any, value: Any) -> Any:
    """A value as an element of this type is kept: a string, or a container made from it.

    A braced list is C++'s list-initialisation of the element, so its values are the
    constructor's arguments - ``std::array<Holder,3> a; a[0] = {1,2,3};`` builds the
    element from the three, as ``Holder(1,2,3)`` builds it.
    """
    if isinstance(value, list) and hasattr(value, "ctype") and value:
        # An object array is a pointer to its first object: *p dereferences to that element.
        return value[0]
    if kind is string:
        return string(value)
    if getattr(kind, "opaque", False):
        return _braced(kind, value) if type(value) is list else _implicit(kind, value)
    if isinstance(value, kind):
        return value
    if isinstance(value, (list, tuple)) and not issubclass(kind, _Container):
        return kind(*value)  # the values of a brace-enclosed initialiser, as C++ passes them
    if issubclass(kind, _Pair):  # a pair made elsewhere - make_pair's, a tuple - as two
        return kind(*value)
    return kind(value)


def _implicit(kind: Any, value: Any) -> Any:
    """A value of another type kept as an element of an opaque ``kind``: C++'s implicit
    conversion, which the element is built from - ``clusters.push_back(j)`` of a
    ``std::vector<BxCluster>`` stores a ``BxCluster`` built from the ``int``, so the vector
    holds the class and not the number.

    Nothing is built for a type no dictionary has resolved, nor for a row of members: a
    mapping is what the layers above hand over for an object already made. Nor is anything
    built from an object of another class: C++ converts a number, a character or a string by
    itself, and any other conversion is a constructor of the class the library would have to
    invent - a reader that hands over the object it read keeps that object.
    """
    made = _resolved_class(kind)
    if not isinstance(made, type) or isinstance(value, (made, Mapping)):
        return value
    if not isinstance(value, (int, float, complex, str, bytes, np.generic, string)):
        return value
    return made(value)


def _braced(kind: Any, values: list[Any]) -> Any:
    """``{1, 2}`` as an element of a library's class, if there is one that takes the values. A
    container takes the list itself: ``{2, 4}`` is those two numbers, not two fours."""
    made = None if str(kind.__cpp_name__).rstrip().endswith("*") else _resolved_class(kind)
    if isinstance(made, type) and issubclass(made, _Container):
        return made(values)
    try:
        return made(*values) if made is not None else values
    except TypeError:
        return values


class string:
    """``std::string``: text that can be changed where it is, as C++'s can.

        >>> s = std.string("hello")
        >>> s += " world"
        >>> s.size(), s.find("world"), s.find("nothing") == std.string.npos
        (11, 6, True)

    A branch of ``/C`` or of ``std::string`` reads what it holds and a tree's
    ``GetEntry`` puts the entry's text into it, which a Python ``str`` could
    not have done in place.
    """

    __slots__ = ("_text",)
    __cpp_name__ = "string"
    #: ``std::string::npos``: what ``find`` gives when it finds nothing.
    npos = NPOS

    def __init__(self, text: Any = "") -> None:
        self._text = text.decode() if isinstance(text, bytes) else str(text)

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return repr(self._text)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, bytes):
            # cppyy converts the bytes to a ``std::string`` and compares the two, so a script
            # that holds one back from ``RFile::Get`` compares it with the bytes it wrote.
            return self._text == other.decode()
        return self._text == str(other) if isinstance(other, (str, string)) else False

    def __hash__(self) -> int:
        return hash(self._text)

    def __len__(self) -> int:
        return len(self._text)

    def __add__(self, other: Any) -> string:
        return string(self._text + str(other))

    def __radd__(self, other: Any) -> string:
        return string(str(other) + self._text)

    def __iadd__(self, other: Any) -> string:
        self._text += str(other)
        return self

    def __getitem__(self, index: Any) -> str:
        return self._text[index]

    def __iter__(self) -> Iterator[str]:
        return iter(self._text)

    def __lt__(self, other: Any) -> bool:
        return self._text < str(other)

    def size(self) -> int:
        return len(self._text)

    length = size

    def empty(self) -> bool:
        return not self._text

    def c_str(self) -> str:
        return self._text

    data = c_str

    def clear(self) -> None:
        self._text = ""

    def assign(self, text: Any) -> None:
        self._text = str(text)

    @property
    def value(self) -> str:
        """The text, read and written as a ``T &`` parameter's reference stores into it.

        A translated ``void f(std::string &s) { s = "x"; }`` holds the caller's string, and
        C++ writes through the reference: the store is the text's, not a new binding of the
        parameter, which the caller would never see.
        """
        return self._text

    @value.setter
    def value(self, text: Any) -> None:
        self._text = text.decode() if isinstance(text, bytes) else str(text)

    def append(self, text: Any) -> string:
        self._text += str(text)
        return self

    def find(self, what: Any, start: int = 0) -> int:
        """Where ``what`` first is from ``start`` on, or :attr:`npos`."""
        found = self._text.find(str(what), start)
        return NPOS if found < 0 else found

    def rfind(self, what: Any) -> int:
        found = self._text.rfind(str(what))
        return NPOS if found < 0 else found

    def substr(self, start: int = 0, count: int = NPOS) -> string:
        return string(self._text[start : start + count])

    def compare(self, other: Any) -> int:
        text = str(other)
        return (self._text > text) - (self._text < text)


class _CharPointer(str):
    """``const char*`` as an element type: text that is no object of its own, so what a
    container of them gives back is a plain ``str``, as PyROOT's does, or ``None`` for null."""

    __slots__ = ()
    __cpp_name__ = "const char*"

    def __new__(cls, text: Any = None) -> Any:  # type: ignore[misc]
        return None if text is None else str(text)


class _Container:
    """What every container class here shares: the name C++ gives it."""

    __slots__ = ()
    __cpp_name__ = ""

    def __destruct__(self) -> None:
        """Release container contents on explicit destruction (``cppyy`` protocol)."""
        clear = getattr(self, "clear", None)
        if clear is not None:
            clear()

    def _destruct(self) -> None:
        """Destroy each element, then clear, as C++'s container destructor does."""
        items = getattr(self, "_items", None)
        if isinstance(items, dict):
            held = list(items.values())
        else:
            held = list(self)
        for item in held:
            destroy = getattr(item, "_destruct", None)
            if callable(destroy):
                destroy()
        clear = getattr(self, "clear", None)
        if callable(clear):
            clear()


class _DeclaredIterator:
    """``std::list<T>::iterator it;``: the iterator a macro declares before it walks.

    A macro keeps the iterator outside the loop and assigns a container's
    ``begin()`` to it - ``std::list<T>::iterator i; for (i = l.begin(); ...)`` - so
    what the declaration makes has to exist, be compared and stepped, and is
    replaced by the value assigned to it. The translator drops the template
    arguments of a nested type name, so one class stands for the iterator of every
    container and for its ``const_iterator``; reading through one that was never
    assigned refuses, there being no element it is at.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "<iterator, no container given>"

    def __eq__(self, other: object) -> bool:
        """Equal to another unassigned one, as two default-made C++ iterators are."""
        return isinstance(other, _DeclaredIterator)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    __hash__ = None  # type: ignore[assignment]

    def __iadd__(self, step: int) -> _DeclaredIterator:
        return self

    def __add__(self, step: int) -> _DeclaredIterator:
        return self

    def __deref__(self) -> Any:
        raise TypeError(
            "an iterator made by a declaration points at no element; assign it a "
            "container's begin() before reading through it"
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.__deref__(), name)


def _wrapped(value: int, dtype: Any) -> int:
    """``value`` as C++ converts one to ``dtype``: modulo its width, then signed.

    ``std::int8_t(300)`` is 44 and ``std::uint8_t(-1)`` is 255, which is what the standard says a
    conversion to a fixed-width type is. NumPy 2 refuses an out-of-range integer instead of wrapping
    it, so the arithmetic is done here rather than left to it.
    """
    bits = dtype.itemsize * 8
    value &= (1 << bits) - 1
    return value - (1 << bits) if dtype.kind == "i" and value >> (bits - 1) else value


class _Typedef:
    """``std::uintptr_t(x)``: the value as that typedef's own type keeps it.

    C++ writes a conversion to a fixed-width type as a call - ``std::int8_t(n)`` - so the
    name is called here too, and the value wrapped to the width and sign the typedef stands for.
    """

    __slots__ = ("dtype", "__cpp_name__")

    def __init__(self, name: str) -> None:
        self.dtype = np.dtype(NUMBERS[name])
        self.__cpp_name__ = name

    def __call__(self, value: Any = 0) -> Any:
        if isinstance(value, str):  # a character, as ``std::int8_t('a')`` converts one
            value = ord(value[0]) if value else 0
        return self.dtype.type(_wrapped(int(value), self.dtype)).item()

    def __repr__(self) -> str:
        return f"<std::{self.__cpp_name__} typedef>"


class _PointerCast:
    """``std::static_pointer_cast<T>(p)``: the pointer ``p``, seen as a ``T*``.

    A cast between pointers to one object changes nothing of what a program can ask of the
    answer: ``*cast`` and ``cast->member`` reach the object ``p`` points at, which is what
    this kit holds a smart pointer as. So ``static_pointer_cast``, ``dynamic_pointer_cast``
    and ``const_pointer_cast`` all answer the pointer they are handed, and the type the cast
    names - ``static_pointer_cast<std::vector<float>>`` - is asked for and kept no further.
    """

    __slots__ = ()

    def __getitem__(self, kind: Any) -> _PointerCast:
        """The type the cast names, which decides nothing the answer differs by."""
        return self

    def __call__(self, value: Any = None) -> Any:
        return value

    def __repr__(self) -> str:
        return "<std pointer cast>"


class _Template:
    """``std.vector``: a class for each element type, by ``[...]`` or by ``(...)``.

    Both spellings give the one class for the one type, so ``isinstance``
    and a tree's check of what it was handed work whichever was used.
    """

    #: C++'s nested iterator names, which a macro declares a variable of
    #: (``std::vector<int>::iterator``) - by the class the declaration makes, and the
    #: ``const_iterator``, which differs from it only in what it may be assigned.
    iterator = _DeclaredIterator
    const_iterator = _DeclaredIterator

    def __init__(self, name: str, arity: int, build: Any) -> None:
        self._name = name
        self._arity = arity
        self._build = build
        self._made: dict[tuple[Any, ...], type] = {}

    def __repr__(self) -> str:
        return f"<std.{self._name} template>"

    def __getitem__(self, arguments: Any) -> Any:
        if self._arity == 1 and _numeric_dtype(arguments):
            key = (cpp_name(arguments),)
            if key not in self._made:
                self._made[key] = self._build(_canonical(arguments))
            return self._made[key]
        return self._general(arguments)

    def _general(self, arguments: Any) -> Any:
        given = arguments if isinstance(arguments, tuple) else (arguments,)
        if len(given) != self._arity:
            raise TypeError(
                f"std::{self._name} takes {self._arity} template argument"
                f"{'' if self._arity == 1 else 's'}, and was given {len(given)}"
            )
        kinds = tuple(element_type(each) for each in given)
        key = _template_key(given, kinds)
        if key not in self._made:
            made = self._build(*(_canonical(kind) for kind in kinds))
            if key[0].startswith("char:") and isinstance(made, type) and issubclass(made, _Vector):
                # Set on a character class only: a number's class keeps the attributes it had, so
                # the exact-shape checks a fast path makes of one (`vectorrows._vector`) hold.
                made.chars = True
            self._made[key] = made
        return self._made[key]

    def __call__(self, *arguments: Any) -> Any:
        """``std.vector(int)``: the class; ``std::vector{1, 2, 3}``, a list: one made from it,
        its element type deduced as C++17 deduces it - from a list, or from the range two
        iterators span."""
        if self._arity == 1 and len(arguments) == 1 and isinstance(arguments[0], list):
            return self[deduced(arguments[0])](arguments[0])
        if self._name == "vector" and len(arguments) == 2 and not any(map(_is_type, arguments)):
            return _ranged_vector(self, arguments[0], arguments[1])
        return self[arguments]

    @property
    def value_type(self) -> _ValueType:
        """``std::map<K, T>::value_type``: the pair a map's elements are - a vector's own
        element, for a one-argument template - which a nested name makes a value of, as
        the translator emits it: subscripted by the template arguments the declaration
        gave, or called bare, when the pair's types are read off the values."""
        return _ValueType(self)


class _ValueType:
    """A container template's ``value_type``: what a nested name of the template makes a
    value of - ``std::map<int, int>::value_type(2, 20)``, emitted as
    ``std.map.value_type['int', 'int'](2, 20)`` because a constructor expression keeps the
    template arguments a plain declaration drops."""

    __slots__ = ("_template",)

    def __init__(self, template: _Template) -> None:
        self._template = template

    def __getitem__(self, arguments: Any) -> Any:
        given = arguments if isinstance(arguments, tuple) else (arguments,)
        kinds = tuple(element_type(each) for each in given)
        if self._template._arity == 2:
            return _pair_class(*kinds)

        def made(*values: Any) -> Any:
            """``value_type<T>(value)``: the element of it - or its default, which a bare
            ``value_type x;`` declaration makes."""
            if not values:
                return _default(kinds[0])
            return _element(kinds[0], values[0])

        return made

    def __call__(self, *values: Any) -> Any:
        """``value_type(key, value)``: the pair of the two, its types read off the values
        when the template's own were dropped - and a one-argument template's element,
        which the value already is."""
        if self._template._arity == 1:
            return values[0]
        return _make_pair(*values)

    def __repr__(self) -> str:
        return f"<std.{self._template._name} value_type>"

#: What each value of a braced list is of for the list to be one of the C++ type beside it.
DEDUCED: tuple[tuple[Any, str], ...] = (
    (bool, "bool"),
    ((int, np.integer), "int"),
    (str, "std::string"),
    ((int, float, np.number), "double"),
)


def deduced(values: list[Any]) -> str:
    """The element type C++17 deduces from a braced list of values: ``{1, 2}`` is ``int``, and
    objects are pointed at, as what a library answers is when a program cannot say its type."""
    if not values:
        return "int"
    for kinds, name in DEDUCED:
        if all(isinstance(value, kinds) for value in values):
            return name
    return f"{type(values[0]).__name__}*"


def _is_type(given: Any) -> bool:
    """Whether a template argument names a type - by name, class or NumPy type."""
    return isinstance(given, (str, type, np.dtype))


def _ranged_vector(template: _Template, first: Any, last: Any) -> Any:
    """``std::vector(first, last)``: a vector of the range, its element type deduced from
    what the iterators give - a number's or a string's as a braced list's is, else the
    class of the first element."""
    values: list[Any] = []
    at = copy.copy(first)
    while at != last:
        deref = getattr(at, "__deref__", None)
        values.append(deref() if deref is not None else at.value)
        at += 1  # ++it on the copy
    plain = all(isinstance(value, (int, float, np.number, str)) for value in values)
    return template[deduced(values) if plain else type(values[0]).__name__](values)


def _bounds(dtype: Any) -> tuple[int, int, int] | None:
    """An integer storage's wrap bounds - least, greatest and its width in bits - or ``None``
    for a floating one, which NumPy keeps however wide the value (too large an infinity)."""
    dtype = np.dtype(dtype)
    if dtype.kind not in "iu":
        return None
    info = np.iinfo(dtype)
    return info.min, info.max, dtype.itemsize * 8


class _Vector(_Container):
    """``std::vector`` of numbers: a NumPy array that grows by doubling, as C++'s does."""

    __slots__ = ("_bounds", "_data", "_size")
    #: The element type, as NumPy calls it.
    dtype: np.dtype[Any] = np.dtype("float64")
    value_type = "double"
    #: Whether the elements are ``char``s, which PyROOT hands out as one-character strings. Set
    #: on the class a ``char`` spelling makes, so ``vector['int8']`` keeps its numbers.
    chars: bool = False

    def __init__(self, *arguments: Any) -> None:
        self._data = np.zeros(0, dtype=self.dtype)
        self._bounds = _bounds(self.dtype)
        self._size = 0
        if arguments:
            self._construct(*arguments)

    def _construct(self, first: Any, *rest: Any) -> None:
        """``vector(n[, value])`` - a real ``n`` taken as C++ converts it, whole - ``vector
        (values)``, or ``vector(begin, end)`` of another's range."""
        if isinstance(first, (int, float, np.integer, np.floating)) and not isinstance(first, bool):
            self.resize(int(first), *rest)
        else:
            self.assign(_ranged(first, rest))

    def _stored(self, value: Any) -> Any:
        """A value as this vector keeps it: for a ``char``, the byte of the character it is;
        a number wider than the platform's element wraps, as a C++ store to it does - a
        64-bit Python int into a 32-bit platform's ``long``."""
        if self.chars and isinstance(value, str):
            return ord(value[0]) if value else 0
        bounds = self._bounds
        if bounds is None or not isinstance(value, (int, float, np.integer, np.floating)):
            return value
        try:
            plain = int(value)  # a float truncates toward zero, as C++ converts it
        except (ValueError, OverflowError):
            return value
        if bounds[0] <= plain <= bounds[1]:
            return value
        bits = bounds[2]
        return ((plain + 2 ** (bits - 1)) % 2**bits) - 2 ** (bits - 1)

    def _shown(self, value: Any) -> Any:
        """A stored element as a read of it gives it: a ``char``'s character, else the value."""
        return chr(int(value) & 0xFF) if self.chars else value

    def _view(self) -> Any:
        """The elements as a NumPy view of the storage - or what a ``data`` replacement gives.

        A class or a test that replaces ``data`` replaces what a read of an element goes
        through, so a replaced one is asked rather than the storage read behind it.
        """
        if self.chars or type(self).data is _NUMERIC_READERS["data"]:
            return self._data[: self._size]
        return self.data()

    def __repr__(self) -> str:
        """``repr`` of a vector is PyROOT's: its elements between braces, as C++ prints them.

        ``python -c "print(ROOT.std.vector['float']([0, 1]))"`` in ROOT prints ``{ 0, 1 }``,
        and a test in ROOT's own suite asserts exactly that, so the elements are rendered the
        way the ``<<`` of a vector renders them rather than as a Python list.
        """
        return self.__str__()

    def __str__(self) -> str:
        """The elements between braces, each as C++'s ``<<`` prints it: ``{ 0, 1, 2 }``."""
        return "{ " + ", ".join(_printed(value) for value in self) + " }"

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[Any]:
        if self.chars:
            return iter([self._shown(value) for value in self._view().tolist()])
        return iter(self._view().tolist())

    def _fast_int(self, index: Any) -> Any:
        """The plain-int index read by the shortest road, or ``NotImplemented``.

        A translated per-event loop indexes every element of every event
        (``pt[i1]`` in df103's reconstruction helpers, millions of times over),
        so when neither the storage nor the bounds check has been replaced it
        takes no view and calls no helper: the same IndexError if the index is
        outside, and the same Python scalar out. A subclass that has replaced
        either - the stl vectors with foreign or byte-swapped storage, and the
        ones a test watches - keeps the whole original protocol instead, since
        its replacements are the contract.
        """
        if type(index) is not int:
            return NotImplemented
        if _Vector.data is not type(self).data or _Vector._checked is not type(self)._checked:
            return NotImplemented
        size = self._size
        if 0 <= index < size:
            return self._shown(self._data[index].item())
        if -size <= index < 0:
            return self._shown(self._data[index + size].item())
        raise IndexError(f"{index} is outside this {self.__cpp_name__} of {size}")

    def __getitem__(self, index: Any) -> Any:
        found = self._fast_int(index)
        if found is not NotImplemented:
            return found
        if isinstance(index, slice):
            return self._view()[index].copy()
        values = self._view()
        at = self._checked(index)
        if (
            type(values) is _ARRAY_TYPE
            and values.ndim == 1
            and values.dtype.kind in "biuf"
            and type(at) is int
            and -values.size <= at < values.size
        ):
            return self._shown(values.item(at))
        return self._shown(values[at].item())

    def __setitem__(self, index: Any, value: Any) -> None:
        if isinstance(index, slice):  # std::sort's range, written back where it was
            self._view()[index] = [self._stored(one) for one in value]
            return
        self._data[self._checked(index)] = self._stored(value)

    def __eq__(self, other: object) -> bool:
        try:
            given = np.asarray(list(other))  # type: ignore[call-overload]
        except TypeError:
            return False
        return bool(len(given) == self._size and np.array_equal(given, self._view()))

    def __lt__(self, other: Any) -> bool:
        """``v < w``: C++'s ``std::lexicographical_compare``, the first element that differs
        deciding and a shorter prefix the lesser - so a ``std::sort`` of a
        ``vector<vector<int>>`` has an order to sort by, as a translated macro's does."""
        try:
            return list(self) < list(other)
        except TypeError:
            return NotImplemented

    def __hash__(self) -> int:
        """What a hashed container hashing this one computes: the same read ``__eq__`` compares,
        so two sequences ``==`` says are equal hash the same. A number hashes as its value;
        an object as the hash of the object it is - which an element of a class defined only
        by its members still hashes, as its own identity."""
        return hash(tuple(self._view()))

    @property
    def __array_interface__(self) -> dict[str, Any]:
        """The memory this vector holds, as NumPy's array interface describes it.

        ROOT gives a vector of numbers one of these so that ``numpy.asarray`` adopts the
        storage instead of copying it - ``_rvec.py``'s ``get_array_interface`` - and it is
        the *vector's* memory the array is a view of, so a write through either is seen by
        both. An empty vector reports the address 1 rather than its own, which is what ROOT
        does because *"Numpy breaks for data pointer of 0 even though the array is empty"* -
        nothing ever reads through it - and the flag beside the address is ``False``, so the
        array is writable and a write through it lands in the vector, as ROOT's does.
        """
        endianness = "<" if sys.byteorder == "little" else ">"
        pointer = 1 if not self._size else self._data.__array_interface__["data"][0]
        return {
            "shape": (self._size,),
            "typestr": f"{endianness}{self.dtype.kind}{self.dtype.itemsize}",
            "version": 3,
            "data": (pointer, False),
        }

    def _checked(self, index: Any) -> int:
        at = int(index)
        at = at + self._size if at < 0 else at
        if not 0 <= at < self._size:
            raise IndexError(f"{index} is outside this {self.__cpp_name__} of {self._size}")
        return at

    def _room(self, size: int) -> None:
        if size > len(self._data):
            grown = np.zeros(max(size, 2 * len(self._data)), dtype=self.dtype)
            grown[: self._size] = self._data[: self._size]
            self._data = grown

    def push_back(self, value: Any) -> None:
        # a fill loop pushes millions of these: the room is only made when it runs out
        size = self._size
        if size >= len(self._data):
            self._room(size + 1)
        self._data[size] = self._stored(value)
        self._size = size + 1

    def __iadd__(self, values: Any) -> Any:
        """``v += values``: PyROOT's ``insert`` of each of them at the end - an ``RVec`` adds
        element by element instead, as its arithmetic does."""
        for value in list(values):
            self.push_back(value)
        return self

    def emplace_back(self, value: Any) -> Any:
        """``emplace_back(value)``: the element added, as C++ hands its reference back.

        A macro takes it as a reference - ``auto &last = v.emplace_back(x)`` - so the
        value just placed is what comes back, which for a number is the stored one.
        """
        self.push_back(value)
        return self._shown(self._data[self._size - 1].item())

    def pop_back(self) -> None:
        self._checked(-1)
        self._size -= 1

    def size(self) -> int:
        return self._size

    def empty(self) -> bool:
        return self._size == 0

    def capacity(self) -> int:
        return len(self._data)

    def reserve(self, size: int) -> None:
        self._room(int(size))

    def clear(self) -> None:
        self._size = 0

    def resize(self, size: int, value: Any = 0) -> None:
        size = int(size)
        self._room(size)
        if size > self._size:
            self._data[self._size : size] = self._stored(value)
        self._size = size

    def assign(self, values: Any, *rest: Any) -> None:
        """Replace everything held with ``values`` - any sequence, array or vector - or with
        C++'s ``assign(n, value)`` or ``assign(first, last)``."""
        values = _assigned(values, rest)
        values = _numeric_vector_input(type(self), values, _NUMERIC_READERS, _ARRAY_TYPE)
        if self.chars and isinstance(values, str):
            values = [ord(letter) for letter in values]
        given = np.asarray(values if isinstance(values, np.ndarray) else list(values))
        if self.chars and given.ndim == 1 and given.dtype.kind in "OU":
            given = np.asarray([self._stored(one) for one in given])
        self._data = given.astype(self.dtype, copy=True).reshape(-1)
        self._size = len(self._data)

    def data(self) -> Any:
        """The elements as a NumPy view - or, for a ``char`` vector, the text it holds.

        C++'s ``std::vector<char>::data()`` is a ``char*``, which PyROOT gives back as a
        ``str``; one of ROOT's own tests reads the text of one back that way.
        """
        if self.chars:
            return "".join(chr(int(value) & 0xFF) for value in self._data[: self._size])
        return self._data[: self._size]

    def at(self, index: int) -> Any:
        return self[index]

    def front(self) -> Any:
        return self[0]

    def back(self) -> Any:
        return self[-1]

    def begin(self) -> _VectorIterator:
        """``begin()``: an iterator at the first element, which ``*it`` and ``it += 1`` use."""
        return _VectorIterator(self, 0)

    def end(self) -> _VectorIterator:
        return _VectorIterator(self, self._size)

    #: ``cbegin()`` and ``cend()``: the same iterators, as C++'s const spellings of them.
    cbegin = begin
    cend = end

    def insert(self, position: Any, *what: Any) -> _VectorIterator:
        """``insert(pos, value)``, ``insert(pos, n, value)`` or ``insert(pos, first, last)``:
        an iterator at the first element put in."""
        at = position._position if isinstance(position, _VectorIterator) else int(position)
        items = list(self)
        items[at:at] = _insertion(what)
        self.assign(items)
        return _VectorIterator(self, at)

    def emplace(self, position: Any, *arguments: Any) -> _VectorIterator:
        """``emplace(pos, value)``: the element made of the arguments put at ``pos`` - for a
        number, the value itself, which is what its constructor makes, and what nothing
        was given for is its zero."""
        return self.insert(position, *(arguments if arguments else (0,)))

    def erase(self, first: Any, last: Any = None) -> _VectorIterator:
        """``erase(pos)``, or ``erase(first, last)``: the elements from ``first`` up to
        ``last`` - or just the one at ``first`` - taken out, and an iterator at the one
        that followed them."""
        at = first._position if isinstance(first, _VectorIterator) else int(first)
        stop = at + 1 if last is None else (
            last._position if isinstance(last, _VectorIterator) else int(last))  # fmt: skip
        items = list(self)
        del items[at:stop]
        self.assign(items)
        return _VectorIterator(self, at)

    def shrink_to_fit(self) -> None:
        """``shrink_to_fit()``: the room past the end given up, which makes the capacity
        the size - a request C++ leaves itself free to refuse, and this one grants."""
        self._data = self._data[: self._size].copy()

    def fill(self, value: Any) -> None:
        """``fill(value)``: every element set to ``value`` - a ``std::array``'s member, which
        the arrays answer too because an array here is the vector of its fixed size."""
        self._data[: self._size] = self._stored(value)


def reinterpreted(held: Any, kind: str, offset: Any = 0) -> Any:
    """``reinterpret_cast<float*>(pool.data() + 64)``: the bytes from there on, seen as numbers.

    The view is into the same memory, so what is written through it is in the pool. Bytes - a
    page's raw memory, which a ``void *`` stands for - are read as the numbers they are laid
    out as, and writable ones are written through. Anything else is handed back: an object is
    itself whatever the type of the pointer to it.
    """
    block = held._data[: held._size] if isinstance(held, _Vector) else held
    if isinstance(block, (bytearray, bytes, memoryview)):
        block = np.frombuffer(block, dtype=np.uint8)
    if not isinstance(block, np.ndarray) or kind not in NUMBERS:
        return held
    if block.itemsize == 0:  # an empty buffer has no width to step in
        return block
    dtype = np.dtype(NUMBERS[kind])
    raw = np.asarray(block).view(np.uint8)[int(offset) * block.itemsize :]
    return raw[: len(raw) - len(raw) % dtype.itemsize].view(dtype)


#: The ``char`` spellings: PyROOT reads such an element as a one-character string, and
#: ``data()`` as the text of the whole vector, because C++'s ``data()`` is a ``char*``.
_CHAR_TYPES = frozenset({"char", "signed char", "unsigned char"})

#: The element types a ``char`` spelling shares with a number: ``int8_t`` *is* ``char`` in C++,
#: so the spelling decides which of the two a vector of it is here.
_ONE_BYTE = (np.dtype("int8"), np.dtype("uint8"))


def _template_key(given: tuple[Any, ...], kinds: tuple[Any, ...]) -> tuple[str, ...]:
    """The key a template's one class is cached under: the type's C++ spelling, and - for a
    one-byte element - whether it was asked for as a character rather than as a number."""
    spelled = tuple(cpp_name(kind) for kind in kinds)
    if len(kinds) != 1 or kinds[0] not in _ONE_BYTE:
        return spelled
    chary = isinstance(given[0], str) and given[0] in _CHAR_TYPES
    return (("char:" if chary else "number:") + spelled[0],)

#: Original numeric reading protocols; later user overrides keep the iterable conversion.
_NUMERIC_READERS = {
    name: getattr(_Vector, name)
    for name in ("__iter__", "__len__", "data", "__getattribute__", "_data", "_size")
}
#: Copy-assignment may bypass only the unchanged native access and custom-operator protocols.
_NUMERIC_ASSIGN_READERS = {
    **_NUMERIC_READERS, "__setattr__": object.__setattr__, "_assign": None,
}


class _ObjectVector(_Container):
    """``std::vector`` of strings or of other containers, kept in a list."""

    __slots__ = ("_items",)
    #: The class every element is made into.
    element: Any = string
    value_type = "string"
    dtype = np.dtype(object)

    def __init__(self, *arguments: Any) -> None:
        self._items: list[Any] = []
        if arguments:
            self._construct(*arguments)

    def _construct(self, first: Any, *rest: Any) -> None:
        if isinstance(first, (int, np.integer)):
            self.resize(int(first), *rest)
        else:
            self.assign(_ranged(first, rest))

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} {self._items!r}>"

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._items)

    def __getitem__(self, index: Any) -> Any:
        return self._items[index]

    def _stored(self, value: Any) -> Any:
        """The element the vector keeps: C++ copies what ``push_back``, ``insert``,
        ``assign``, ``resize`` and ``operator=`` are given, so a caller that goes on
        changing its own object - one ``Electron e`` refilled between its ``push_back``es
        (roottest's cms-00 rename trio) - does not change the vector's items. A native
        element's conversion already copied it; a string and a class held by value are
        copied here, the law a set and a map hold theirs with (``_held``); a pair copies
        as C++'s does, member by member, so a pointer it holds keeps naming its original
        object (roottest's ``readauto`` pushes a branch and its ``TClonesArray`` as one);
        one of the kit's own containers - a user subclass, an object-storage vector, a
        nested container a factory made - keeps the reference it was given, the protocol
        those adapters measured."""
        kept = _vector_value(self.element, value, _converted)
        if self.element is string:
            return string(kept)
        if _native_vector_value(self.element):
            return kept
        if issubclass(self.element, _Pair):
            one, two = self.element.kinds
            return self.element(_held(one, kept.first), _held(two, kept.second))
        if issubclass(self.element, _Container):
            return kept  # one of the kit's own containers: its protocol keeps the reference
        return _held(self.element, kept)

    def __setitem__(self, index: Any, value: Any) -> None:
        if isinstance(index, slice):
            # ``std::sort`` writes its sorted range back with a whole slice, and each of the
            # values in it is one element: converting the *list* as one element would build a
            # pair of pairs - a vector of two ``pair<int, TH1F>`` read as one
            # ``pair<pair<...>, pair<...>>`` - and then fail converting an element that is no
            # number.
            self._items[index] = [self._stored(one) for one in value]
            return
        if self._assign_element(index, value):
            return
        self._items[index] = self._stored(value)

    def _assign_element(self, index: int, value: Any) -> bool:
        if (type(index) is not int or type(value) is not self.element
                or not _native_vector_value(self.element)):
            return False
        if not -len(self._items) <= index < len(self._items):
            return False
        target = self._items[index]
        return _assign_vector_value(self.element, target, value, _converted)

    def __eq__(self, other: object) -> bool:
        try:
            return bool(self._items == list(other))  # type: ignore[call-overload]
        except TypeError:
            return False

    def __lt__(self, other: Any) -> bool:
        """``v < w`` of two vectors of objects: C++'s ``std::lexicographical_compare`` over
        the elements, which orders two of these exactly when it orders their elements - a
        vector of ``int``s, and not one of a class that has no ``<``."""
        try:
            return self._items < list(other)
        except TypeError:
            return NotImplemented

    def __hash__(self) -> int:
        """The items hashed one by one - the same elements ``__eq__`` compares - so that a
        hashed container can hold this one as an element."""
        return hash(tuple(self._items))

    def push_back(self, value: Any) -> None:
        self._items.append(self._stored(value))

    def __iadd__(self, values: Any) -> Any:
        """``v += values``: PyROOT's ``insert`` of each of them at the end."""
        for value in list(values):
            self.push_back(value)
        return self

    def emplace_back(self, *args: Any) -> Any:
        """``emplace_back(args...)``: an element made of ``args`` - a thread started from a
        function, a four-vector of its components - or the one value given.

        C++ answers the element's reference, and a macro takes it as one - ``auto &guard =
        guards.emplace_back(name)`` - so the very object the vector now holds is returned.
        """
        made = getattr(self.element, "emplaced", None) or _resolved_class(self.element)
        if made is not None and not (len(args) == 1 and isinstance(args[0], made)):
            self._items.append(made(*args))
            return self._items[-1]
        if len(args) != 1:
            self._items.append(self.element(*args))
            return self._items[-1]
        self.push_back(*args)
        return self._items[-1]

    def pop_back(self) -> None:
        self._items.pop()

    def size(self) -> int:
        return len(self._items)

    def empty(self) -> bool:
        return not self._items

    def reserve(self, size: int) -> None:
        """``reserve``: room made ahead, which a Python list makes as it grows."""

    def capacity(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def resize(self, size: int, value: Any = None) -> None:
        del self._items[size:]
        while len(self._items) < size:
            self._items.append(_default(self.element) if value is None else
                               self._stored(value))  # fmt: skip

    def assign(self, values: Any, *rest: Any) -> None:
        """Replace everything held, as a vector of numbers does."""
        items = _assigned(values, rest)
        if (
            isinstance(items, (list, tuple))
            and len(items) == 1
            and isinstance(items[0], (list, tuple, _ObjectVector))
            and (
                _smart_pointer(str(self.value_type))
                or str(self.value_type).rstrip().endswith("*")
            )
        ):
            items = items[0]
        self._items = [self._stored(value) for value in items]

    def data(self) -> list[Any]:
        return self._items

    def at(self, index: int) -> Any:
        return self._items[index]

    def front(self) -> Any:
        return self._items[0]

    def back(self) -> Any:
        return self._items[-1]

    def begin(self) -> _VectorIterator:
        """``begin()``: an iterator at the first element, which ``*it`` and ``it += 1`` use."""
        return _VectorIterator(self, 0)

    def end(self) -> _VectorIterator:
        return _VectorIterator(self, len(self._items))

    #: ``cbegin()`` and ``cend()``: the same iterators, as C++'s const spellings of them.
    cbegin = begin
    cend = end

    def insert(self, position: Any, *what: Any) -> _VectorIterator:
        """``insert(pos, value)``, ``insert(pos, n, value)`` or ``insert(pos, first, last)``:
        an iterator at the first element put in."""
        at = position._position if isinstance(position, _VectorIterator) else int(position)
        items = list(self)
        items[at:at] = _insertion(what)
        self.assign(items)
        return _VectorIterator(self, at)

    def emplace(self, position: Any, *arguments: Any) -> _VectorIterator:
        """``emplace(pos, args...)``: an element made of ``args`` - as ``emplace_back`` makes
        one - put at ``pos``; an iterator at it, and at the element's own default when no
        argument was given."""
        single = len(arguments) == 1
        made = getattr(self.element, "emplaced", None) or _resolved_class(self.element)
        if made is not None and not (single and isinstance(arguments[0], made)):
            return self.insert(position, made(*arguments))
        if not single:
            held = _default(self.element) if not arguments else self.element(*arguments)
            return self.insert(position, held)
        return self.insert(position, *arguments)

    def erase(self, first: Any, last: Any = None) -> _VectorIterator:
        """``erase(pos)``, or ``erase(first, last)``: the elements from ``first`` up to
        ``last`` - or just the one at ``first`` - taken out, and an iterator at the one
        that followed them."""
        at = first._position if isinstance(first, _VectorIterator) else int(first)
        stop = at + 1 if last is None else (
            last._position if isinstance(last, _VectorIterator) else int(last))  # fmt: skip
        items = list(self)
        del items[at:stop]
        self.assign(items)
        return _VectorIterator(self, at)

    def shrink_to_fit(self) -> None:
        """``shrink_to_fit()``: a Python list keeps no spare room, so there is nothing to
        give up - the size the capacity already is."""

    def fill(self, value: Any) -> None:
        """``fill(value)``: every element set to ``value`` - a ``std::array``'s member,
        which the arrays answer too because an array here is the vector of its fixed
        size. Each element is the kept copy an assignment of one is."""
        self._items[:] = [self._stored(value) for _ in self._items]


class _VectorIterator:
    """A ``std::vector`` iterator: ``*it`` - here the iterator itself - is the element it is at.

    A translated macro writes ``(*it)->GetMin()`` as ``it.GetMin()`` and
    ``cout << *it`` as ``cout << it``, so the element's attributes are the
    iterator's, and :meth:`__deref__` is what a stream writes.
    """

    def __init__(self, owner: Any, position: int) -> None:
        self._owner, self._position = owner, position

    def __value_copy__(self) -> _VectorIterator:
        """``auto it = begin``: the same position over the same container, not a copy of it."""
        return type(self)(self._owner, self._position)

    def _element(self) -> Any:
        """The thing at :attr:`_position` - read through the owner, which is what an
        iterator of another container overrides, as a set's does."""
        return self._owner[self._position]

    def __deref__(self) -> Any:
        return self._element()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        # Smart pointers are held as their pointees. Resolve get() before forwarding
        # to the element, whose own get() may be an unrelated application method.
        if name == "get" and _smart_pointer(getattr(self._owner, "value_type", "")):
            return self.__deref__
        return getattr(self.__deref__(), name)

    def __float__(self) -> float:
        return float(self.__deref__())

    def __int__(self) -> int:
        """``printf("%d", *it)``: the number the iterator is at, as ``%g`` reads it through
        :meth:`__float__`."""
        return int(self.__deref__())

    def __iadd__(self, step: int) -> _VectorIterator:
        self._position += int(step)
        return self

    def __add__(self, step: int) -> _VectorIterator:
        return type(self)(self._owner, self._position + int(step))

    def __radd__(self, step: int) -> _VectorIterator:
        """``n + it``: the same iterator ``it + n`` is, since C++ writes both."""
        return self.__add__(step)

    def __sub__(self, other: Any) -> Any:
        if isinstance(other, _VectorIterator):
            return self._position - other._position
        return type(self)(self._owner, self._position - int(other))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _VectorIterator):
            return NotImplemented
        return self._owner is other._owner and self._position == other._position

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __lt__(self, other: _VectorIterator) -> bool:
        return self._position < other._position

    __hash__ = None  # type: ignore[assignment]


class _SetIterator(_VectorIterator):
    """A ``std::set`` iterator: the element at a place among the elements in order.

    A set holds its elements unordered here, so an iterator counts off the sorted
    ones instead of indexing the container as a vector's does, and
    ``for (std::set<float>::const_iterator i = s.begin(); i != s.end(); ++i)`` steps
    them in the order iteration gives.
    """

    def _element(self) -> Any:
        return self._owner._ordered()[self._position]


def _insertion(what: Sequence[Any]) -> list[Any]:
    """What ``insert`` puts in: one value, ``n`` copies of one, or another vector's range."""
    if len(what) == 2 and isinstance(what[0], (_VectorIterator, np.ndarray)):
        return list(_ranged(what[0], what[1:]))
    if len(what) == 2:
        return [what[1]] * int(what[0])
    return [what[0]]


def _assigned(values: Any, rest: tuple[Any, ...]) -> Any:
    """What ``assign`` puts in: ``values``, or ``n`` copies of a value, or a range's."""
    return _insertion((values, *rest)) if rest else values


def _apart(first: Any, last: Any) -> int:
    """How many elements lie from one pointer into an array up to another: both are the array
    from there on, and one past its end is empty, wherever NumPy says that is."""
    if not len(last) or not len(first):
        return len(first)
    ends = [each.__array_interface__["data"][0] for each in (first, last)]
    return int((ends[1] - ends[0]) // first.strides[0])


def _stream_range(first: Any, last: Any) -> list[Any] | None:
    """The values between two ``istream_iterator`` s, or None for any other pair."""
    if not (isinstance(first, _istreams.istream_iterator)
            and isinstance(last, _istreams.istream_iterator)):
        return None
    values: list[Any] = []
    at = first
    while at != last:
        values.append(at.__deref__())
        at += 1
    return values


def _ranged(first: Any, rest: Sequence[Any]) -> Any:
    """What a vector is made of: ``first``, or the elements from iterator ``first`` up to
    iterator ``rest[0]`` of the same vector - C++'s ``vector(begin, end)``, which an array's
    ``vector(a, a + 3)`` is too."""
    if (
        not rest
        and isinstance(first, (list, tuple))
        and len(first) == 2
        and isinstance(first[0], _istreams.istream_iterator)
        and isinstance(first[1], _istreams.istream_iterator)
    ):
        first, rest = first[0], (first[1],)
    if rest:
        streamed = _stream_range(first, rest[0])
        if streamed is not None:
            return streamed
    if rest and isinstance(first, np.ndarray) and isinstance(rest[0], np.ndarray):
        return first[: _apart(first, rest[0])]
    if not (rest and isinstance(first, _VectorIterator) and isinstance(rest[0], _VectorIterator)):
        return first
    return [first._owner[at] for at in range(first._position, rest[0]._position)]


def _printed(value: Any) -> str:
    """``value`` as C++'s ``<<`` prints it: an integer as it is, a float to six significant
    digits, a bool as ``1``/``0``, a string as its characters - what a PyROOT test reads back
    from ``str(vector)``."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _vector_class(kind: Any) -> type:
    """The class ``std::vector<kind>`` is, made once per element type."""
    name = f"vector<{cpp_name(kind)}>"
    if isinstance(kind, np.dtype):
        members = {"dtype": kind, "value_type": cpp_name(kind), "__cpp_name__": name}
        made = _register_vector_value(type(name, (_Vector,), {"__slots__": (), **members}),
                                      kind, True)
        return _register_vector_assignment(made, "std", _NUMERIC_ASSIGN_READERS)
    members = {"element": kind, "value_type": cpp_name(kind), "__cpp_name__": name}
    return _register_vector_value(type(name, (_ObjectVector,), {"__slots__": (), **members}),
                                  kind, False)


def _element(kind: Any, value: Any) -> Any:
    """A value as an element of type ``kind`` is kept in a map or pair."""
    if isinstance(kind, np.dtype):
        return np.asarray(value, dtype=kind).item()
    return _converted(kind, value)


def _smart_pointer(name: str) -> bool:
    return name.partition("<")[0] in SMART_POINTERS


def _held(kind: Any, value: Any) -> Any:
    """``value`` as a set or a map keeps it: C++ stores a *copy* of what ``insert`` and
    ``m[k] = v`` are given, so a caller that goes on changing its own object - the
    ``TJsonEx1`` ``TJsonEx13::Init`` inserts four times, each turn with other members -
    does not change what the container holds. A number, a string and a pointer stand for
    themselves; a class held by value and a container are copied."""
    if isinstance(kind, np.dtype) or value is None or kind is string:
        return value
    if getattr(kind, "opaque", False):
        name = str(kind.__cpp_name__).rstrip()
        if name.endswith("*") or _smart_pointer(name):
            return value  # moving or sharing a pointer preserves the identity of its pointee
    return copy.deepcopy(value)


def _default(kind: Any) -> Any:
    """What a new element of type ``kind`` is before anything is put in it: zero, or empty."""
    if isinstance(kind, np.dtype):
        return np.zeros((), dtype=kind).item()
    if getattr(kind, "opaque", False):
        return _constructed(kind)
    return kind()


def _constructed(kind: Any) -> Any:
    """A default-made object of an opaque element type the adapter names a class for -
    ``RBinIndex()`` - or ``None``: a null pointer, or a type made only from arguments."""
    if str(kind.__cpp_name__).rstrip().endswith("*"):
        return None
    made = _resolved_class(kind)
    try:
        return made() if made is not None else None
    except TypeError:
        return None


class _Pair(_Container):
    """``std::pair``: ``first`` and ``second``, and unpacked as two things."""

    __slots__ = ("first", "second")
    kinds: tuple[Any, Any] = (np.dtype("float64"), np.dtype("float64"))
    #: Where each member starts, as a ``pair<int,double>`` is laid out - the same table the
    #: plain :class:`~pycxx.std.objects.Pair` carries, so every pair value answers a
    #: member's offset the one way, whichever of the two classes holds it.
    _cxx_offsets_: ClassVar[dict[str, int]] = {"first": 0, "second": 8}

    def __init__(self, first: Any = None, second: Any = None) -> None:
        one, two = self.kinds
        self.first = _default(one) if first is None else _element(one, first)
        self.second = _default(two) if second is None else _element(two, second)

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} ({self.first!r}, {self.second!r})>"

    def assign(self, value: Any) -> None:
        """``p = {a, b}`` and ``p = q``: the two members filled, as ``operator=`` fills them.

        A pair is an object - one a macro takes a reference to, or reaches through a
        pointer - so C++ assigns into the pair the name stands for rather than making
        another, and both members are converted to the pair's own two types.
        """
        one, two = self.kinds
        first, second = value
        self.first = _element(one, first)
        self.second = _element(two, second)

    def __iter__(self) -> Iterator[Any]:
        return iter((self.first, self.second))

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Any:
        return (self.first, self.second)[index]

    def __eq__(self, other: object) -> bool:
        try:
            return tuple(self) == tuple(other)  # type: ignore[arg-type]
        except TypeError:
            return False

    def __hash__(self) -> int:
        """The two members, hashed as the tuple ``__eq__`` compares - a pair may be the
        element a hashed container holds."""
        return hash(tuple(self))


class _Tuple(tuple):  # type: ignore[type-arg]
    """``std::tuple`` as a container holds it: each value of its own type, read by ``std::get``.

    A tuple on its own is Python's, made of what it is given; an element is converted to the
    types the container was declared with, as ``v.emplace_back(1, 2.5, true)`` converts its
    arguments, and one nothing was given for holds each type's zero.
    """

    __slots__ = ()
    kinds: ClassVar[tuple[Any, ...]] = ()

    def __new__(cls, *values: Any) -> Any:
        if len(values) == 1 != len(cls.kinds):  # another tuple, or a pair, to be converted
            values = tuple(values[0])
        if not values:
            return super().__new__(cls, [_default(kind) for kind in cls.kinds])
        return super().__new__(cls, map(_element, cls.kinds, values))

    def __getnewargs__(self) -> Any:
        """What a copy is made of: the values, as a declaration gives them."""
        return tuple(self)


@functools.cache
def _tuple_class(kinds: tuple[Any, ...], name: str) -> type:
    """The class of the elements of a ``std::vector<std::tuple<...>>``, one for its types."""
    return type(name, (_Tuple,), {"__slots__": (), "kinds": kinds, "__cpp_name__": name})


def _pair_class(first: Any, second: Any) -> type:
    name = f"pair<{cpp_name(first)},{cpp_name(second)}>"
    members = {"kinds": (first, second), "__cpp_name__": name}
    return type(name, (_Pair,), {"__slots__": (), **members})


class _Map(_Container):
    """``std::map``: kept in key order, with ``operator[]`` making what it does not find.

    Iterating gives pairs, as cppyy's does - ``for key, value in m`` unpacks
    them - and ``m[key]`` of a key not there puts a zero or an empty one in,
    as C++'s does.
    """

    __slots__ = ("_items",)
    kinds: tuple[Any, Any] = (string, np.dtype("float64"))

    def __init__(self, items: Any = None) -> None:
        self._items: dict[Any, Any] = {}
        if items is not None:
            pairs = items.items() if isinstance(items, dict) else items
            for key, value in pairs:
                # A braced list is C++'s ``map(initializer_list)``, which *inserts* each pair:
                # a key written twice keeps the value it was first given, where ``m[k] = v``
                # replaces it. ``std::map<int,std::string> m{{0,"a"},{0,"b"}}`` holds ``a``.
                if self._key(key) in self._items:
                    continue
                self[key] = value

    def _key(self, key: Any) -> Any:
        return _element(self.kinds[0], key)

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} {dict(self.items())!r}>"

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        made = _pair_class(*self.kinds)
        for key, value in self.items():
            yield made(key, value)

    def __contains__(self, key: Any) -> bool:
        return self._key(key) in self._items

    def __getitem__(self, key: Any) -> Any:
        found = self._key(key)
        if found in self._items:
            return self._items[found]
        kept = _held(self.kinds[0], found)
        self._items[kept] = _default(self.kinds[1])
        return self._items[kept]

    def __setitem__(self, key: Any, value: Any) -> None:
        found = self._key(key)
        if found not in self._items:  # a key already there keeps the copy it was put in as
            found = _held(self.kinds[0], found)
        self._items[found] = _held(self.kinds[1], _element(self.kinds[1], value))

    def items(self) -> list[tuple[Any, Any]]:
        """Every key and its value, in the key order a ``std::map`` keeps."""
        return [(key, self._items[key]) for key in _by_less(self._items)]

    def keys(self) -> list[Any]:
        return [key for key, _ in self.items()]

    def values(self) -> list[Any]:
        return [value for _, value in self.items()]

    def size(self) -> int:
        return len(self._items)

    def empty(self) -> bool:
        return not self._items

    def clear(self) -> None:
        self._items.clear()

    def count(self, key: Any) -> int:
        return int(key in self)

    def at(self, key: Any) -> Any:
        if key not in self:
            raise IndexError(f"{key!r} is not a key of this {self.__cpp_name__}")
        return self._items[self._key(key)]

    def erase(self, target: Any, last: Any = None) -> Any:
        """``erase(key)``: whether the key was there. ``erase(it)`` or ``erase(first, last)``:
        the pair or range taken out, and an iterator at the pair that followed it - the form
        a loop erasing as it goes writes, and the reason ``erase`` answers a map's own
        iterator back."""
        if last is not None:
            keys = self.keys()
            start = target._position if isinstance(target, _MapIterator) else int(target)
            stop = last._position if isinstance(last, _MapIterator) else int(last)
            for key in keys[start:stop]:
                self._items.pop(key, None)
            return _MapIterator(self, min(start, len(self)))
        if isinstance(target, _MapIterator):
            key = target._key()
            at = target._position
            self._items.pop(self._key(key), None)
            return _MapIterator(self, at)
        return int(self._items.pop(self._key(target), None) is not None)

    def contains(self, key: Any) -> bool:
        """``contains(key)``: whether the key is held - C++20's question, which a ``find``
        answers with an iterator and this one with what a program writes an ``if`` on."""
        return key in self

    def insert(self, pair: Any) -> _MapRange:
        """``insert(pair)``: the element put in where its key belongs, or the one already
        there left as it is - and the ``pair<iterator, bool>`` C++ answers with, the place
        it is at and whether the key was new, which a loop counting what it inserted asks."""
        key, value = pair
        fresh = key not in self
        if fresh:
            self[key] = value
        return _MapRange(self.find(key), fresh)

    def insert_or_assign(self, key: Any, value: Any) -> None:
        """``insert_or_assign(key, value)``: the value put in whether or not the key was
        there - the assignment C++17 spells as an insertion, where ``insert`` leaves a
        key that is already held with the value it has."""
        self[key] = value

    def try_emplace(self, key: Any, *arguments: Any) -> None:
        """``try_emplace(key, args...)``: the value made of ``args`` put in only when the
        key is not held - the emplacement C++17 made safe to call twice, where
        ``operator[]`` would have overwritten what the first call put in."""
        if key in self:
            return
        if not arguments:
            self[key] = _default(self.kinds[1])
            return
        self[key] = arguments[0] if len(arguments) == 1 else self.kinds[1](*arguments)

    def emplace(self, *arguments: Any) -> None:
        """``emplace(key, value)``, ``emplace(pair)``: the pair made where it goes, which here
        is the pair inserted as ``insert`` does - a key already there keeps its value, as
        C++'s ``emplace`` leaves it.

        ``emplace(std::piecewise_construct, ...)`` builds the pair from the tuples and
        is what a map of ``unique_ptr`` is filled through, so its arguments are read
        through the forward-as-tuple wrappers as their first elements.
        """
        if arguments and getattr(arguments[0], "__cpp_name__", "") == "piecewise_construct":
            parts = [getattr(each, "_values", each) for each in arguments[1:]]
            key, value = [part[0] if isinstance(part, tuple) and part else part for part in parts]
            self[key] = value
            return
        if len(arguments) == 1:
            self.insert(arguments[0])
            return
        key, value = arguments[0], arguments[1]
        if key not in self:
            self[key] = value

    def begin(self) -> _MapIterator:
        """``begin()``: an iterator at the first key, which ``it += 1`` moves along."""
        return _MapIterator(self, 0)

    def end(self) -> _MapIterator:
        """``end()``: the iterator one past the last key."""
        return _MapIterator(self, len(self._items))

    #: ``cbegin()`` and ``cend()``: the same iterators, as C++'s const spellings of them.
    cbegin = begin
    cend = end

    def find(self, key: Any) -> _MapIterator:
        """``find(key)``: an iterator at ``key``, or ``end()`` for a key not there."""
        keys = self.keys()
        found = self._key(key)
        return _MapIterator(self, keys.index(found) if found in self._items else len(keys))

    def lower_bound(self, key: Any) -> _MapIterator:
        """``lower_bound(key)``: an iterator at the first key not before ``key`` - the place an
        ordered map answers a lookup with, or ``end()`` when every key is before it."""
        keys = self.keys()
        found = self._key(key)
        at = next((at for at, held in enumerate(keys) if not held < found), len(keys))
        return _MapIterator(self, at)

    def upper_bound(self, key: Any) -> _MapIterator:
        """``upper_bound(key)``: an iterator at the first key after ``key``, or ``end()``."""
        keys = self.keys()
        found = self._key(key)
        at = next((at for at, held in enumerate(keys) if found < held), len(keys))
        return _MapIterator(self, at)

    def equal_range(self, key: Any) -> _MapRange:
        """``equal_range(key)``: the lower bound and the upper bound as the one
        ``pair<iterator, iterator>`` C++ gives back, read by its two members."""
        return _MapRange(self.lower_bound(key), self.upper_bound(key))

    def __eq__(self, other: object) -> bool:
        """``a == b``: the same keys holding equal values - what C++ compares, and not the
        order a hashed map would keep them in."""
        if not isinstance(other, _Map):
            return NotImplemented
        return self._items == other._items

    def __hash__(self) -> int:
        """The pairs, hashed without an order - the same pairs ``__eq__`` compares, however
        a hashed map would have kept them."""
        return hash(frozenset(self._items.items()))


class _MapRange:
    """``std::pair`` of two things a map answers with: the two iterators of ``equal_range``,
    or ``insert``'s iterator and whether its key was new - read by the members a pair's are,
    ``first`` and ``second``."""

    __slots__ = ("first", "second")

    def __init__(self, first: Any, second: Any) -> None:
        self.first, self.second = first, second

    def __iter__(self) -> Iterator[Any]:
        return iter((self.first, self.second))


class _MapIterator:
    """A ``std::map`` iterator: ``it->first``, ``it->second`` (assignable), ``++it``."""

    def __init__(self, owner: _Map, position: int) -> None:
        self._owner, self._position = owner, position

    def __value_copy__(self) -> _MapIterator:
        return _MapIterator(self._owner, self._position)

    def _key(self) -> Any:
        return self._owner.keys()[self._position]

    @property
    def first(self) -> Any:
        return self._key()

    @property
    def second(self) -> Any:
        return self._owner[self._key()]

    @second.setter
    def second(self, value: Any) -> None:
        self._owner[self._key()] = value

    def __iadd__(self, step: int) -> _MapIterator:
        self._position += int(step)
        return self

    def __add__(self, step: int) -> _MapIterator:
        return _MapIterator(self._owner, self._position + int(step))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _MapIterator):
            return NotImplemented
        return self._owner is other._owner and self._position == other._position

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = None  # type: ignore[assignment]


def _map_class(key: Any, value: Any) -> type:
    name = f"map<{cpp_name(key)},{cpp_name(value)}>"
    members = {"kinds": (key, value), "__cpp_name__": name}
    return type(name, (_Map,), {"__slots__": (), **members})


def _ordered_key(value: Any) -> Any:
    """C++ compares nested sequences lexicographically, including sets of vectors."""
    if isinstance(value, (_ObjectVector, _Vector, _Set)):
        return tuple(_ordered_key(item) for item in value)
    return value


class _OrderedKeys(list[Any]):
    """Sorted storage for ordered C++ keys that do not provide a Python hash."""

    def _position(self, value: Any) -> tuple[int, bool]:
        from bisect import bisect_left

        key = _ordered_key(value)
        index = bisect_left(self, key, key=_ordered_key)
        return index, index < len(self) and not key < _ordered_key(self[index])

    def __contains__(self, value: object) -> bool:
        return self._position(value)[1]

    def add(self, value: Any) -> None:
        index, found = self._position(value)
        if not found:
            self.insert(index, value)

    def discard(self, value: Any) -> None:
        index, found = self._position(value)
        if found:
            self.pop(index)


class _Set(_Container):
    """``std::set``: each distinct element once, iterated in order - and, as cppyy's is, true
    when it holds anything. A ``char`` given as a one-letter string, as cppyy gives one back,
    is kept as that string."""

    __slots__ = ("_items",)
    kind: Any = np.dtype("float64")

    def __init__(self, items: Any = None) -> None:
        #: The elements, as the keys they are: in the order they came, whatever their hashes.
        self._items: dict[Any, None] | _OrderedKeys = {}
        for item in items if items is not None else ():
            self.insert(item)

    def _value(self, value: Any) -> Any:
        if isinstance(value, str) and isinstance(self.kind, np.dtype) and self.kind.itemsize == 1:
            return value
        return _element(self.kind, value)

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} {self._ordered()!r}>"

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._ordered())

    def __contains__(self, value: Any) -> bool:
        return self._value(value) in self._items

    def __bool__(self) -> bool:
        return bool(self._items)

    def size(self) -> int:
        return len(self._items)

    def empty(self) -> bool:
        return not self._items

    def clear(self) -> None:
        self._items.clear()

    def count(self, value: Any) -> int:
        return int(value in self)

    def find(self, value: Any) -> _SetIterator:
        """``find(value)``: an iterator at the element equal to ``value``, or ``end()`` when
        there is none - a map's find over the elements a set holds, since a set's element
        is its own key."""
        order = self._ordered()
        at = order.index(self._value(value)) if value in self else len(order)
        return _SetIterator(self, at)

    def _assign(self, values: Any) -> None:
        """Construct the replacement before clearing, including for self-assignment."""
        replacement = type(self)(values)
        self.clear()
        for value in replacement:
            self.insert(value)

    def _ordered(self) -> list[Any]:
        """The elements in the order iteration gives them, which is what an iterator of a set
        counts off: a set has no place to index, so its iterator is a step count. The order is
        the element order a ``std::set`` promises; an unordered spelling overrides it with the
        order its own hash table keeps, which asks no ``<`` of the elements."""
        if isinstance(self._items, _OrderedKeys):
            return list(self._items)
        return _by_less(self._items)

    def begin(self) -> _SetIterator:
        """``begin()``: an iterator at the first element, which ``*it`` and ``it += 1`` use."""
        return _SetIterator(self, 0)

    def end(self) -> _SetIterator:
        """``end()``: the iterator one past the last element."""
        return _SetIterator(self, len(self))

    #: ``cbegin()`` and ``cend()``: the same iterators, as C++'s const spellings of them.
    cbegin = begin
    cend = end

    def insert(self, value: Any) -> None:
        kept = _held(self.kind, self._value(value))
        if isinstance(self._items, dict):
            if not self.__cpp_name__.startswith("unordered_"):
                try:
                    hash(kept)
                except TypeError:
                    self._items = _OrderedKeys(sorted(self._items, key=_ordered_key))
                    self._items.add(kept)
                    return
            self._items.setdefault(kept)
            return
        self._items.add(kept)

    def erase(self, target: Any, last: Any = None) -> Any:
        """``erase(value)``: how many were taken out - one, or none if it was not there;
        ``erase(it)`` or ``erase(first, last)``: an iterator at the element after the removed
        position or range, as C++'s set erases through an iterator."""
        if isinstance(target, _SetIterator) or last is not None:
            order = self._ordered()
            start = target._position if isinstance(target, _SetIterator) else int(target)
            stop = start + 1 if last is None else (
                last._position if isinstance(last, _SetIterator) else int(last))  # fmt: skip
            for value in order[start:stop]:
                self._erase_one(value)
            return _SetIterator(self, start)
        return self._erase_one(target)

    def _erase_one(self, value: Any) -> int:
        """``erase(value)`` of one element: how many were taken out - one, or none."""
        found = int(value in self)
        if isinstance(self._items, _OrderedKeys):
            self._items.discard(self._value(value))
        else:
            self._items.pop(self._value(value), None)
        return found

    def _tally(self) -> dict[Any, int]:
        """Every element with how often it is held - what two of these are compared by, since
        an order C++ leaves unspecified cannot be compared element by element."""
        return dict.fromkeys(self._items, 1)

    def __eq__(self, other: object) -> bool:
        """``a == b``: each element held as often as in the other, which is all C++ can compare
        of a container whose order it does not promise."""
        if not isinstance(other, _Set):
            return NotImplemented
        if isinstance(getattr(self, "_items", None), _OrderedKeys) or isinstance(
            getattr(other, "_items", None), _OrderedKeys
        ):
            return list(self) == list(other)
        return self._tally() == other._tally()

    def __hash__(self) -> int:
        """The elements, hashed without an order - the same tally ``__eq__`` compares."""
        return hash(frozenset(self._items))

    def _lexicographical(self, other: object) -> int | None:
        """How this set compares with ``other`` as a sequence, or ``None`` for another kind.

        C++ gives every standard container ``operator<``: the elements in order, compared
        one with the next and the first difference deciding, and the shorter of two equal
        prefixes the lesser - ``std::set<std::set<char>>`` holds sets, so it is their
        ``<`` that orders it, and a set of its own holds none.
        """
        if not isinstance(other, _Set):
            return None
        mine, theirs = self._ordered(), other._ordered()
        for one, two in zip(mine, theirs, strict=False):
            if one == two:
                continue
            return -1 if one < two else 1
        return (len(mine) > len(theirs)) - (len(mine) < len(theirs))

    def __lt__(self, other: object) -> bool:
        """``a < b``: lexicographically, as C++'s ``operator<`` of two sets compares them."""
        found = self._lexicographical(other)
        if found is None:
            return NotImplemented
        return found < 0

    def __le__(self, other: object) -> bool:
        """``a <= b``: lexicographically, as C++'s ``operator<=`` of two sets compares them."""
        found = self._lexicographical(other)
        if found is None:
            return NotImplemented
        return found <= 0

    def __gt__(self, other: object) -> bool:
        """``a > b``: lexicographically, as C++'s ``operator>`` of two sets compares them."""
        found = self._lexicographical(other)
        if found is None:
            return NotImplemented
        return found > 0

    def __ge__(self, other: object) -> bool:
        """``a >= b``: lexicographically, as C++'s ``operator>=`` of two sets compares them."""
        found = self._lexicographical(other)
        if found is None:
            return NotImplemented
        return found >= 0


class _ObjectSet(_Set):
    """``std::set`` of a class's objects: a list, keyed by the class's own ``==`` and ``<``.

    C++ asks an ordered set for no hash - it is the ``operator<`` the class declares, and an
    element already held is the one ``==`` calls equal - where a Python set hashes its
    elements and a translated ``operator==`` leaves the class unhashable, as Python's own
    rule has it.  The elements are kept in an order of that ``<``, so iteration is the
    order a ``std::set`` promises, and no hash is asked of any of them.
    """

    __slots__ = ()

    def __init__(self, items: Any = None) -> None:
        self._items: list[Any] = []
        for item in items if items is not None else ():
            self.insert(item)

    def _at(self, value: Any) -> int | None:
        """Where the element equal to ``value`` is, or ``None`` - what a set's lookup asks."""
        held = self._value(value)
        return next((at for at, other in enumerate(self._items) if other == held), None)

    def __contains__(self, value: Any) -> bool:
        return self._at(value) is not None

    def insert(self, value: Any) -> None:
        held = _held(self.kind, self._value(value))
        if self._at(held) is None:
            self._items.append(held)

    def _erase_one(self, value: Any) -> int:
        """``erase(value)``: whether it was there, taken out - one entry, as a set holds one."""
        at = self._at(value)
        if at is None:
            return 0
        del self._items[at]
        return 1

    def count(self, value: Any) -> int:
        return int(self._at(value) is not None)

    def _ordered(self) -> list[Any]:
        """The elements in the ``<`` order the class declares."""
        return _by_less(self._items)

    def _tally(self) -> dict[Any, int]:
        return dict.fromkeys(range(len(self._items)), 1)

    def __eq__(self, other: object) -> bool:
        """``a == b``: the same elements, compared by the class's own ``==`` - an order the
        ``<`` gives is compared by walking the two, since one may be ``<``-equal and not
        ``==``-equal, as C++ allows."""
        if not isinstance(other, _Set):
            return NotImplemented
        mine = self._ordered()
        theirs = other._ordered()
        if len(mine) != len(theirs):
            return False
        pairs = zip(mine, theirs, strict=False)
        return all(one == two or not (one < two or two < one) for one, two in pairs)

    __hash__ = None  # type: ignore[assignment]


class _ObjectMultiset(_ObjectSet):
    """``std::multiset`` of a class's objects: every insertion kept, and counted by ``==``."""

    __slots__ = ("_counts",)

    def __init__(self, items: Any = None) -> None:
        self._items: list[Any] = []
        self._counts: list[int] = []
        for item in items if items is not None else ():
            self.insert(item)

    def __len__(self) -> int:
        return sum(self._counts)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._flat())

    def __bool__(self) -> bool:
        return bool(self._items)

    def size(self) -> int:
        return len(self)

    def empty(self) -> bool:
        return not self._items

    def clear(self) -> None:
        self._items.clear()
        self._counts.clear()

    def _flat(self) -> list[Any]:
        return [value for value, count in zip(self._items, self._counts, strict=True)
                for _ in range(count)]

    def _ordered(self) -> list[Any]:
        """The copies in order, as many as there are of each - what an iterator steps over."""
        pairs = sorted(zip(self._items, self._counts, strict=True), key=lambda pair: pair[0])
        return [value for value, count in pairs for _ in range(count)]

    def insert(self, value: Any) -> None:
        held = _held(self.kind, self._value(value))
        at = self._at(held)
        if at is None:
            self._items.append(held)
            self._counts.append(1)
            return
        self._counts[at] += 1

    def count(self, value: Any) -> int:
        at = self._at(value)
        return 0 if at is None else self._counts[at]

    def _erase_one(self, value: Any) -> int:
        """``erase(value)``: how many copies were taken out - every one of them, as C++ does."""
        at = self._at(value)
        if at is None:
            return 0
        found = self._counts.pop(at)
        del self._items[at]
        return found

    def _tally(self) -> dict[Any, int]:
        return dict(enumerate(self._counts))

    def __eq__(self, other: object) -> bool:
        """``a == b``: the same copies in the same order, which for a multiset is the ``<``
        order C++ keeps its elements in - not the order they were inserted in, which two
        multisets holding the same elements may disagree about."""
        if not isinstance(other, _Set):
            return NotImplemented
        mine, theirs = self._ordered(), other._ordered()
        if len(mine) != len(theirs):
            return False
        pairs = zip(mine, theirs, strict=False)
        return all(one == two or not (one < two or two < one) for one, two in pairs)

    __hash__ = None  # type: ignore[assignment]


def _set_class(kind: Any) -> type:
    name = f"set<{cpp_name(kind)}>"
    members: dict[str, Any] = {"kind": kind, "value_type": cpp_name(kind), "__cpp_name__": name}
    base: type = _Set
    if not isinstance(kind, np.dtype):
        #: The element a class-valued set holds, as a vector's class holds one - what a
        #: complex of it is read from, and what a branch of it writes the records of.
        members["element"] = kind
        #: A class's objects are keyed by the class's own ``==``: a translated
        #: ``operator==`` leaves the class unhashable, and C++ asks an ordered set for none.
        base = _ObjectSet
    return type(name, (base,), {"__slots__": (), **members})


class _Multiset(_Set):
    """``std::multiset``: in order, and an element as many times as it was inserted."""

    __slots__ = ("_counts",)

    def __init__(self, items: Any = None) -> None:
        self._counts: dict[Any, int] = {}
        for item in items if items is not None else ():
            self.insert(item)

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} {self._flat()!r}>"

    def _flat(self) -> list[Any]:
        kept = sorted(self._counts.items(), key=lambda pair: (pair[0],))
        return [value for value, count in kept for _ in range(count)]

    def _ordered(self) -> list[Any]:
        """The copies in order, as many as there are of each - what an iterator steps over."""
        return self._flat()

    def __len__(self) -> int:
        return sum(self._counts.values())

    def __iter__(self) -> Iterator[Any]:
        return iter(self._flat())

    def __contains__(self, value: Any) -> bool:
        return self._value(value) in self._counts

    def __bool__(self) -> bool:
        return bool(self._counts)

    def count(self, value: Any) -> int:
        return int(self._counts.get(self._value(value), 0))

    def insert(self, value: Any) -> None:
        found = self._value(value)
        if found not in self._counts:
            found = _held(self.kind, found)
        self._counts[found] = self._counts.get(found, 0) + 1

    def _erase_one(self, value: Any) -> int:
        """``erase(value)``: every copy of it taken out, and how many there were."""
        found = int(self.count(value))
        self._counts.pop(self._value(value), None)
        return found

    def size(self) -> int:
        return len(self)

    def empty(self) -> bool:
        return not self._counts

    def clear(self) -> None:
        self._counts.clear()

    def _tally(self) -> dict[Any, int]:
        """Every element with how often it is held, which is how a ``multiset`` is compared:
        the counts differ from a ``set``'s even where the elements do not."""
        return self._counts


def _multiset_class(kind: Any) -> type:
    name = f"multiset<{cpp_name(kind)}>"
    members: dict[str, Any] = {"kind": kind, "value_type": cpp_name(kind), "__cpp_name__": name}
    base: type = _Multiset
    if not isinstance(kind, np.dtype):
        members["element"] = kind
        base = _ObjectMultiset
    return type(name, (base,), {"__slots__": (), **members})


#: The templates, by the name C++ gives each.


def _rebuilt(owner: Any, values: Any) -> None:
    """A sequence's elements replaced by ``values``, in place - which is how the list
    operations that reorder one are done here."""
    owner.clear()
    for value in values:
        owner.push_back(value)


class _Unset:
    """A value no element can be, for the first of a run."""


def _list_sorted(self: Any) -> None:
    """``sort()``: the elements in order, in place."""
    _rebuilt(self, sorted(self))


def _list_unique(self: Any) -> None:
    """``unique()``: a run of equal elements cut to one, as C++'s does."""
    kept: list[Any] = []
    last: Any = _Unset
    for value in self:
        if isinstance(last, _Unset) or value != last:
            kept.append(value)
        last = value
    _rebuilt(self, kept)


def _list_reversed(self: Any) -> None:
    """``reverse()``: the elements the other way round, in place."""
    _rebuilt(self, list(self)[::-1])


def _list_removed(self: Any, value: Any) -> None:
    """``remove(value)``: every element equal to it taken out."""
    _rebuilt(self, [held for held in self if held != value])


def _list_removed_if(self: Any, predicate: Any) -> None:
    """``remove_if(pred)``: every element ``pred`` holds of taken out - the removal a
    predicate decides, where ``remove`` asks the element itself."""
    _rebuilt(self, [held for held in self if not predicate(held)])


def _list_splice(self: Any, position: Any, other: Any, first: Any = None,
                 last: Any = None) -> None:
    """``splice(pos, other)`` - or ``splice(pos, other, it)``, or ``splice(pos, other,
    first, last)`` - the elements moved out of ``other`` into this list before ``pos``:
    the elements themselves rather than copies, so the list they left no longer holds
    them and shrinks by as many as were moved."""
    at = position._position if isinstance(position, _VectorIterator) else int(position)
    if first is None:
        moved, rest = list(other), []
    else:
        start = first._position if isinstance(first, _VectorIterator) else int(first)
        stop = start + 1 if last is None else (
            last._position if isinstance(last, _VectorIterator) else int(last))  # fmt: skip
        held = list(other)
        moved, rest = held[start:stop], held[:start] + held[stop:]
    items = list(self)
    items[at:at] = moved
    _rebuilt(self, items)
    _rebuilt(other, rest)


def _list_class(kind: Any) -> type:
    """``std::list``: the sequence that grows at both ends, and the sorting and reordering
    only a list has - ``sort``, ``unique``, ``reverse`` and ``remove``, each in place."""
    base = _vector_class(kind)
    name = f"list<{cpp_name(kind)}>"
    made = type(name, (base,), {"__slots__": (), "__cpp_name__": name})
    for word, method in (("push_front", _push_front), ("pop_front", _pop_front),
                         ("pop_back", _pop_back), ("sort", _list_sorted),
                         ("unique", _list_unique), ("reverse", _list_reversed),
                         ("remove", _list_removed), ("remove_if", _list_removed_if),
                         ("splice", _list_splice)):  # fmt: skip
        setattr(made, word, method)
    return made


def _sequence_class(word: str) -> Callable[[Any], type]:
    """``std::list`` and ``std::deque``: a vector of the kind, by their own name, that grows at
    its front as well as at its back."""

    def build(kind: Any) -> type:
        base = _vector_class(kind)
        name = f"{word}<{cpp_name(kind)}>"
        made = type(name, (base,), {"__slots__": (), "__cpp_name__": name})
        made.push_front = _push_front  # type: ignore[attr-defined]
        made.pop_front = _pop_front  # type: ignore[attr-defined]
        made.pop_back = _pop_back  # type: ignore[attr-defined]
        return made

    return build


def _forward_list_class(kind: Any) -> type:
    """``std::forward_list``: the sequence whose additions are at its front, as its name says -
    iterating gives the last thing added first, which is the order C++ gives."""
    base = _vector_class(kind)
    name = f"forward_list<{cpp_name(kind)}>"
    made = type(name, (base,), {"__slots__": (), "__cpp_name__": name})
    made.push_front = _push_front  # type: ignore[attr-defined]
    made.emplace_front = _push_front  # type: ignore[attr-defined]
    made.pop_front = _pop_front  # type: ignore[attr-defined]
    made.insert_after = _forward_insert_after  # type: ignore[attr-defined]
    return made


def _forward_insert_after(self: Any, position: Any, *what: Any) -> _VectorIterator:
    """``insert_after(pos, value)`` - or the count and range forms, which ``insert``'s
    reading of the arguments gives - the value put in after the element ``pos`` is at,
    which is where a singly-linked list adds one."""
    at = position._position if isinstance(position, _VectorIterator) else int(position)
    items = list(self)
    items[at + 1 : at + 1] = _insertion(what)
    _rebuilt(self, items)
    return _VectorIterator(self, at + 1)


def _push_front(self: Any, value: Any) -> None:
    items = [value, *self]
    self.clear()
    for item in items:
        self.push_back(item)


def _pop_front(self: Any) -> None:
    items = list(self)[1:]
    self.clear()
    for item in items:
        self.push_back(item)


def _pop_back(self: Any) -> None:
    items = list(self)[:-1]
    self.clear()
    for item in items:
        self.push_back(item)


def _hashed_elements(self: Any) -> list[Any]:
    """The elements in the order the hash table keeps them - or the sorted order, when the
    elements order themselves - the iteration of an unordered spelling, which C++ promises
    nothing of and so asks no ``<`` of the elements: a set of vectors of histograms is a C++
    type, and only its *ordered* spelling is not."""
    return _by_less(self._items)


def _hashed_tally(self: Any) -> list[Any]:
    """The copies in the order the hash table keeps them, as many of each as was inserted -
    or the sorted order, when the elements order themselves - the iteration of an
    ``unordered_multiset``, which asks no ``<`` of the elements."""
    items = [value for value, count in self._counts.items() for _ in range(count)]
    return sorted(items) if _ordered_by_less(items) else items


def _hashed_copies(self: Any) -> list[Any]:
    """The copies a multiset of a class's objects holds, in the order the hash table keeps
    them - or the ``<`` order, when the class orders itself. An unordered multiset holds
    each element as often as it was inserted, so what it is compared by is every copy, not
    the distinct elements its ``_items`` names."""
    items = self._flat()
    return sorted(items) if _ordered_by_less(items) else items


def _by_less(items: Iterable[Any]) -> list[Any]:
    """The elements in order, where they order themselves. A container of pointers to objects
    that do not is in the order of their addresses in C++, which is whatever the allocations
    came to: here it is the order the elements were put in."""
    held = list(items)
    if _ordered_by_less(held):
        return sorted(held)
    try:
        return sorted(held, key=_ordered_key)
    except TypeError:
        return held


def _ordered_by_less(items: list[Any]) -> bool:
    """Do these elements order themselves - a ``<`` their own kind defines, as a number's, a
    string's and a ROOT object's do, and a container of objects does not?  The elements of
    one container are of one kind, so the first answers for all: a ``<`` is one any of the
    kind's bases wrote, and none that only ``object``'s is."""
    if not items:
        return False
    return _orders(type(items[0]))


def _orders(kind: type) -> bool:
    """Does a kind compare with a ``<`` of its own - one its bases wrote, and none that only
    ``object``'s is?

    A vector's ``<`` is C++'s ``lexicographical_compare`` of what it holds, so it orders a
    sequence of numbers and not one of classes with no ``<``: the answer for a container is
    the answer for its element type, which is what an ordered set of vectors is sorted by.
    """
    if issubclass(kind, _ObjectVector):
        return _orders(kind.element)
    return issubclass(kind, _Vector) or any(
        "__lt__" in vars(base) for base in kind.__mro__[:-1]
    )


def _renamed(word: str, build: Callable[..., type]) -> Callable[..., type]:
    """``std::unordered_map`` and its kin: the ordered container, by their own name. An order
    C++ leaves unspecified is the hash table's own, which asks no ``<`` of the elements -
    the honest order for a spelling whose elements may have no comparison C++ ever asked of
    them, as an ``unordered_set<vector<TH1F>>`` does not."""

    def made(*kinds: Any) -> type:
        base = build(*kinds)
        name = word + base.__cpp_name__[base.__cpp_name__.index("<") :]  # type: ignore[attr-defined]
        members: dict[str, Any] = {"__slots__": (), "__cpp_name__": name}
        if issubclass(base, _Multiset):
            members["_flat"] = _hashed_tally
        elif issubclass(base, _ObjectMultiset):
            # A multiset of a class's objects keeps a count beside each distinct element, so
            # the copies are what it holds - the distinct elements are not all of them.
            members["_ordered"] = _hashed_copies
        elif issubclass(base, _Set):
            members["_ordered"] = _hashed_elements
        return type(name, (base,), members)

    return made


class _MultiMap(_Container):
    """``std::multimap``: pairs kept in key order, a key as often as it is inserted."""

    __slots__ = ("_pairs",)
    kinds: tuple[Any, Any] = (np.dtype("float64"), np.dtype("float64"))

    def __init__(self, items: Any = None) -> None:
        self._pairs: list[Any] = []
        for item in items or ():
            self.insert(item)

    def __len__(self) -> int:
        return len(self._pairs)

    def __iter__(self) -> Iterator[Any]:
        return iter(list(self._pairs))

    def size(self) -> int:
        return len(self._pairs)

    def empty(self) -> bool:
        return not self._pairs

    def clear(self) -> None:
        self._pairs.clear()

    def count(self, key: Any) -> int:
        return sum(1 for pair in self._pairs if pair.first == key)

    def items(self) -> list[tuple[Any, Any]]:
        return [(pair.first, pair.second) for pair in self._pairs]

    def __getitem__(self, index: int) -> Any:
        """The pair at ``index`` in key order: what an iterator at that place reads."""
        return self._pairs[index]

    def begin(self) -> _VectorIterator:
        return _VectorIterator(self, 0)

    def end(self) -> _VectorIterator:
        return _VectorIterator(self, len(self._pairs))

    #: ``cbegin()`` and ``cend()``: the same iterators, as C++'s const spellings of them.
    cbegin = begin
    cend = end

    def insert(self, pair: Any) -> None:
        """``insert(p)``: after every pair whose key is not greater, as C++ keeps them."""
        first, second = pair
        made = _pair_class(*self.kinds)(first, second)
        at = sum(1 for held in self._pairs if not made.first < held.first)
        self._pairs.insert(at, made)

    def __eq__(self, other: object) -> bool:
        """``a == b``: the same pairs, once - each of one found among those of the other, so
        that the order a hashed multimap keeps them in does not decide it."""
        if not isinstance(other, _MultiMap):
            return NotImplemented
        unclaimed = [tuple(held) for held in other._pairs]
        if len(unclaimed) != len(self._pairs):
            return False
        for pair in self._pairs:
            found = tuple(pair)
            if found not in unclaimed:
                return False
            unclaimed.remove(found)
        return True

    def __hash__(self) -> int:
        """The pairs, hashed without an order and without a count - a hash is only asked to
        agree on maps ``==`` says are equal, and the pairs those compare are these."""
        return hash(frozenset(tuple(pair) for pair in self._pairs))


def _multimap_class(key: Any, value: Any) -> type:
    name = f"multimap<{cpp_name(key)},{cpp_name(value)}>"
    members = {"kinds": (key, value), "__cpp_name__": name}
    return type(name, (_MultiMap,), {"__slots__": (), **members})


class _Valarray:
    """``std::valarray<T>``: the numeric array whose arithmetic is element-wise.

    The values are a plain list, so the arithmetic is Python's own and never a
    vectorised library's rounding.  The slice machinery - ``std::slice``,
    ``gslice``, and the ``slice_array`` family - is refused in a full sentence,
    which the suite's own use never reaches.
    """

    __slots__ = ("_values",)
    #: The element type, as C++ spells it; the factory sets the real one per class.
    element = "double"

    def __init__(self, *arguments: Any) -> None:
        self._values: list[Any] = []
        if len(arguments) == 1 and isinstance(arguments[0], int) \
                and not isinstance(arguments[0], bool):
            self._values = [0] * arguments[0]
        elif len(arguments) == 2 and isinstance(arguments[1], int) \
                and hasattr(arguments[0], "__iter__") and not isinstance(arguments[0], str):
            self._values = list(arguments[0])[: arguments[1]]
        elif len(arguments) == 1 and isinstance(arguments[0], (list, tuple)):
            self._values = list(arguments[0])
        elif arguments:
            self._values = list(arguments)

    def _new(self, values: list[Any]) -> Any:
        """A valarray of this class from ``values``, which the arithmetic answers in."""
        return type(self)(*values)

    def _with(self, other: Any, op: Any) -> Any:
        """The element-wise answer of this array with another array or one value -
        which is what every ``std::valarray`` arithmetic is."""
        if isinstance(other, _Valarray):
            if len(other._values) != len(self._values):
                raise ValueError(f"std::valarray arithmetic of {len(self._values)} and "
                                 f"{len(other._values)} values, which C++ leaves undefined")
            return self._new([op(a, b) for a, b in
                                zip(self._values, other._values, strict=True)])
        return self._new([op(a, other) for a in self._values])

    def _by(self, other: Any, op: Any) -> None:
        """The compound assignment: each value takes the answer of ``op`` with the other
        array's or the one value's, in place."""
        if isinstance(other, _Valarray):
            if len(other._values) != len(self._values):
                raise ValueError(f"std::valarray arithmetic of {len(self._values)} and "
                                 f"{len(other._values)} values, which C++ leaves undefined")
            self._values = [op(a, b) for a, b in
                            zip(self._values, other._values, strict=True)]
        else:
            self._values = [op(a, other) for a in self._values]

    def __add__(self, other: Any) -> Any:
        return self._with(other, operator.add)

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        return self._with(other, operator.sub)

    def __rsub__(self, other: Any) -> Any:
        return self._new([operator.sub(other, a) for a in self._values]) \
            if not isinstance(other, _Valarray) else self._with(other, operator.sub)

    def __mul__(self, other: Any) -> Any:
        return self._with(other, operator.mul)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Any:
        return self._with(other, operator.truediv)

    def __rtruediv__(self, other: Any) -> Any:
        return self._new([operator.truediv(other, a) for a in self._values]) \
            if not isinstance(other, _Valarray) else self._with(other, operator.truediv)

    def __mod__(self, other: Any) -> Any:
        return self._with(other, operator.mod)

    def __rmod__(self, other: Any) -> Any:
        return self._new([operator.mod(other, a) for a in self._values]) \
            if not isinstance(other, _Valarray) else self._with(other, operator.mod)

    def __neg__(self) -> Any:
        return self._new([-a for a in self._values])

    def __iadd__(self, other: Any) -> Any:
        self._by(other, operator.add)
        return self

    def __isub__(self, other: Any) -> Any:
        self._by(other, operator.sub)
        return self

    def __imul__(self, other: Any) -> Any:
        self._by(other, operator.mul)
        return self

    def __itruediv__(self, other: Any) -> Any:
        self._by(other, operator.truediv)
        return self

    def __imod__(self, other: Any) -> Any:
        self._by(other, operator.mod)
        return self

    def _positions(self, selector: Any) -> list[int] | None:
        """The positions a selection names - a ``std::slice``'s, a ``std::gslice``'s, the
        ones a mask of booleans keeps true, or the indices an array of them gives - or
        ``None`` when the selector is a plain index."""
        if isinstance(selector, _StdSlice):
            return [selector.start + step * selector.stride for step in range(selector.size)]
        if isinstance(selector, gslice):
            return selector.positions()
        if isinstance(selector, _Valarray):
            kept = list(selector._values)
            if kept and all(type(each) is bool for each in kept):
                return [at for at, each in enumerate(kept) if each and at < len(self._values)]
            return [int(each) for each in kept]
        return None

    def __getitem__(self, index: Any) -> Any:
        positions = self._positions(index)
        if positions is not None:
            return self._new([self._values[at] for at in positions])
        return self._values[index]

    def __setitem__(self, index: Any, value: Any) -> None:
        positions = self._positions(index)
        if positions is None:
            self._values[index] = value
            return
        if isinstance(value, _Valarray):
            for at, each in zip(positions, value._values, strict=True):
                self._values[at] = each
            return
        for at in positions:
            self._values[at] = value

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Any:
        return iter(self._values)

    def __repr__(self) -> str:
        return f"<std::valarray<{self.element}> {self._values!r}>"

    def size(self) -> int:
        """``size()``: how many values the array holds."""
        return len(self._values)

    def sum(self) -> Any:
        """``sum()``: the total of the values, or the kind's zero where there are none."""
        return sum(self._values) if self._values else 0

    def min(self) -> Any:
        """``min()``: the least of the values."""
        return min(self._values)

    def max(self) -> Any:
        """``max()``: the greatest of the values."""
        return max(self._values)

    def apply(self, function: Any) -> Any:
        """``apply(f)``: a new valarray, each value the function of the one it stands at."""
        return self._new([function(a) for a in self._values])

    def resize(self, count: int, value: Any = 0) -> None:
        """``resize(n[, v])``: ``n`` values, the new ones ``v`` and the kept ones kept."""
        if count < len(self._values):
            del self._values[count:]
        self._values.extend([value] * (count - len(self._values)))

    def shift(self, places: int) -> Any:
        """``shift(n)``: a new array with ``n`` zeroes before the values - or after,
        for a negative ``n`` - which C++'s shift is."""
        width = len(self._values)
        if places >= 0:
            return self._new([0] * min(places, width)
                              + self._values[:max(width - places, 0)])
        return self._new(self._values[-places:] + [0] * min(-places, width))

    def cshift(self, places: int) -> Any:
        """``cshift(n)``: a new array with the values rotated by ``n``, which wraps."""
        if not self._values:
            return self._new([])
        at = places % len(self._values)
        return self._new(self._values[at:] + self._values[:at])

    def swap(self, other: _Valarray) -> None:
        """``swap(other)``: the two arrays' values exchanged."""
        self._values, other._values = other._values, self._values


class _StdSlice:
    """``std::slice``: a valarray's stride selection - where it starts, how many it
    takes, and how far apart they are.

    Named ``_StdSlice`` here: the module keeps Python's own ``slice`` for the
    NumPy arrays its containers are, and ``std.slice`` is the namespace's name.
    """

    __slots__ = ("start", "size", "stride")

    def __init__(self, start: int, size: int, stride: int) -> None:
        self.start = int(start)
        self.size = int(size)
        self.stride = int(stride)

    def __repr__(self) -> str:
        return f"<std::slice({self.start}, {self.size}, {self.stride})>"


class gslice:
    """``std::gslice``: the general selection - a start and, per dimension, how many and
    how far apart, whose every combination is one position."""

    __slots__ = ("start", "lengths", "strides")

    def __init__(self, start: int, lengths: Any, strides: Any) -> None:
        self.start = int(start)
        self.lengths = [int(each) for each in _valarray_values(lengths)]
        self.strides = [int(each) for each in _valarray_values(strides)]

    def positions(self) -> list[int]:
        """Every position the selection names, in the order C++'s gslice_array keeps."""
        at = [self.start]
        for length, stride in zip(self.lengths, self.strides, strict=True):
            at = [base + step * stride for base in at for step in range(length)]
        return at

    def __repr__(self) -> str:
        return f"<std::gslice({self.start}, {self.lengths}, {self.strides})>"


def _valarray_values(given: Any) -> list[Any]:
    """The values a gslice's lengths or strides were given in - a valarray's, or any
    sequence's."""
    if isinstance(given, _Valarray):
        return list(given._values)
    return list(given)


def _valarray_class(kind: Any) -> type:
    """The class ``std::valarray<kind>`` is, made once per element type."""
    name = f"valarray<{cpp_name(kind)}>"
    members = {"element": cpp_name(kind), "__cpp_name__": name}
    return type(name, (_Valarray,), {"__slots__": (), **members})


def _span_class(kind: Any) -> type:
    """The class ``std::span<kind>`` is: the one span, whichever element it views."""
    return _Span


TEMPLATES: dict[str, _Template] = {
    "vector": _Template("vector", 1, _vector_class),
    "valarray": _Template("valarray", 1, _valarray_class),
    "span": _Template("span", 1, _span_class),
    "map": _Template("map", 2, _map_class),
    "pair": _Template("pair", 2, _pair_class),
    "set": _Template("set", 1, _set_class),
    "list": _Template("list", 1, _list_class),
    "deque": _Template("deque", 1, _sequence_class("deque")),
    "multimap": _Template("multimap", 2, _multimap_class),
    "multiset": _Template("multiset", 1, _multiset_class),
    "forward_list": _Template("forward_list", 1, _forward_list_class),
    "complex": _Template("complex", 1, _stdlib.complex_type),
    "atomic": _Template("atomic", 1, _stdlib.atomic_type),
    "unordered_map": _Template("unordered_map", 2, _renamed("unordered_map", _map_class)),
    "unordered_set": _Template("unordered_set", 1, _renamed("unordered_set", _set_class)),
    "unordered_multimap": _Template(
        "unordered_multimap", 2, _renamed("unordered_multimap", _multimap_class)
    ),
    "unordered_multiset": _Template(
        "unordered_multiset", 1, _renamed("unordered_multiset", _multiset_class)
    ),
}

#: The template heads whose product is a container - one that holds elements to iterate -
#: against a wrapper that merely has a type parameter, ``complex`` or ``atomic``.
_CONTAINER_HEADS = frozenset(TEMPLATES) - {"atomic", "complex", "span"}


def _count(first: Any, last: Any, value: Any) -> int:
    """``std::count(first, last, value)``: count of elements equal to ``value``."""
    found = 0
    at = copy.copy(first)
    while at != last:
        if at.__deref__() == value:
            found += 1
        at += 1
    return found


def _distance(first: Any, last: Any) -> int:
    """``std::distance(first, last)``: how many steps from one iterator to the other - by
    their difference, or, for an iterator that only steps forward, by counting the steps."""
    try:
        return int(last - first)
    except TypeError:
        pass
    steps, at = 0, copy.copy(first)
    while at != last:
        at += 1  # ++it, on a copy: an iterator's += may step it in place
        steps += 1
    return steps


def _make_pair(first: Any, second: Any) -> Any:
    """``std::make_pair(first, second)``: a ``std::pair`` of the two, of their own types.

    C++ deduces the pair's types from the values with ``std::decay``, so a
    string literal and a number give ``pair<string,double>`` as they do there.
    """
    return _pair_class(_canonical(element_type(_deduced_type(first))),
                       _canonical(element_type(_deduced_type(second))))(first, second)


def _deduced_type(value: Any) -> Any:
    """The type C++ deduces for a value handed to ``make_pair``, as a name that
    :func:`element_type` takes."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (int, np.integer)):
        return "int" if -(2**31) <= int(value) < 2**31 else "long"
    if isinstance(value, (float, np.floating)):
        return "double"
    given = type(value)
    return given if issubclass(given, (string, _Container)) else str(value)


def _make_tuple(*values: Any) -> tuple[Any, ...]:
    """``std::make_tuple(a, b, ...)``: a tuple of the values, which ``std::get`` reads."""
    return tuple(values)


class _Got:
    """One ``std::get<i>``, bound to its index: the ``i``-th of a tuple, pair, array or
    variant - and, where that ``i``-th is the cell a stored ``std::forward_as_tuple``
    gave in a name's place, the write into the name it was made of.

    A value that is none of those is a tuple of one, as C++ makes a lone
    value given where a ``std::tuple<T>`` is wanted, so ``get<0>`` is it.
    """

    __slots__ = ("_index",)

    def __init__(self, index: Any) -> None:
        self._index = index

    def _of(self, held: Any) -> Any:
        index = self._index
        if hasattr(held, "first") and hasattr(held, "second"):  # a pair, either kind
            return (held.first, held.second)[int(index)]
        if hasattr(held, "alternatives"):  # a std::variant, by alternative's name or count
            if isinstance(index, str) and held.holds(index):
                return held.held
            if not isinstance(index, str) and held.index() == int(index):
                return held.held
            raise _stdlib.bad_variant_access(
                f"std::get<{index}> of a variant holding {held.kind}"
            )
        if isinstance(held, (tuple, list)) or is_vector(held):
            return held[int(index)]
        if int(index) == 0:
            return held
        raise IndexError(f"std::get<{index}> of a lone {type(held).__name__}, which has one")

    def __call__(self, held: Any) -> Any:
        found = self._of(held)
        return found.value if isinstance(found, _cells.Cell) else found

    def __setcall__(self, held: Any, value: Any) -> Any:
        """``std::get<0>(t) = v`` of a reference tuple: into the name its cell stands
        for.  A value tuple refuses, as C++'s does not compile it."""
        found = self._of(held)
        if isinstance(found, _cells.Cell):
            found.value = value
            return value
        raise TypeError(f"std::get<{self._index}> of a {type(held).__name__} holds its "
                        "values, not references, so nothing can be written through it")


class _GetTemplate:
    """``std::get<i>(t)``: the ``i``-th of a tuple, pair, array or variant - and the
    reference a stored ``std::forward_as_tuple`` keeps, written through."""

    def __repr__(self) -> str:
        return "<std.get template>"

    def __getitem__(self, index: Any) -> Any:
        return _Got(index)


def _unbraced(values: Iterable[Any]) -> list[Any]:
    """A braced initialiser's values, with C++'s brace elision taken off: ``{{1, 2, 3}}`` of a
    one-dimensional array is ``{1, 2, 3}``, which is what a member declared
    ``std::array<int,3> a {{0,0,0}};`` hands over."""
    kept = list(values)
    if len(kept) == 1 and isinstance(kept[0], (list, tuple)):
        return list(kept[0])
    return kept


class _ArrayTemplate:
    """``std.array['double', 3]``: a vector of that many, filled from the list it is given.

    It is the vector class of its element type, so it indexes, iterates and
    converts as one; that it never grows is left to the macro.
    """

    def __repr__(self) -> str:
        return "<std.array template>"

    def __getitem__(self, arguments: tuple[Any, Any]) -> Any:
        kind, size = arguments
        vector = _arrayed(kind)

        def made(values: Iterable[Any] = ()) -> Any:
            filled = vector(int(size))
            for index, value in enumerate(_unbraced(values)):
                filled[index] = value
            return filled

        return made

    def __call__(self, values: list[Any]) -> Any:
        """``std::array{1, 2, 3}``: its element type and size deduced from the list."""
        return self[deduced(values), len(values)](values)


def _range_span(first: Any, last: Any, name: str) -> tuple[Any, int, int]:
    """The container and the half-open span that the two ends of a range name.

    A range arrives as the emitter leaves it: two iterators of one vector, or a
    pointer and the tail it leaves over - ``a, a + n`` is ``a`` and ``a[n:]``, so the
    end is what the first still holds after the second's. The container itself, not a
    copy of the span, is what an algorithm gets, because C++ writes back through the
    iterators and a copy would swallow the write.
    """
    if isinstance(first, _VectorIterator) and isinstance(last, _VectorIterator):
        if first._owner is not last._owner:
            raise TypeError(f"std::{name}() over the ends of two different containers; "
                            "give it the begin() and end() of one of them.")
        return first._owner, first._position, last._position
    if not isinstance(first, _VectorIterator) and hasattr(first, "__len__") \
            and hasattr(last, "__len__"):
        return first, 0, len(first) - len(last)
    raise TypeError(f"std::{name}() over a range xrdroot cannot follow back to its container; "
                    "give it v.begin(), v.end() or a pointer and its end.")


def _shuffle(first: Any, last: Any, engine: Any = None) -> None:
    """``std::shuffle(begin, end, g)``: the span's elements in an order ``g`` draws."""
    from .objects import shuffle_range

    shuffle_range(*_range_span(first, last, "shuffle"), engine)


def _fill(first: Any, last: Any, value: Any) -> None:
    """``std::fill(begin, end, value)``: every element of the span set."""
    from .objects import fill_range

    fill_range(*_range_span(first, last, "fill"), value)


def _generate(first: Any, last: Any, generate: Any) -> None:
    """``std::generate(begin, end, gen)``: ``gen()`` called into each element in turn."""
    from .objects import generate_range

    generate_range(*_range_span(first, last, "generate"), generate)


def _next_permutation(first: Any, last: Any) -> bool:
    """``std::next_permutation(begin, end)``: the next permutation, in place."""
    from .objects import next_permutation_range

    return next_permutation_range(*_range_span(first, last, "next_permutation"))


def _write_place(out: Any, name: str) -> tuple[Any, int]:
    """The container an algorithm writes through the output iterator ``out``, and where.

    C++ hands an algorithm a place in a container to store its answers at, and the
    container - not a copy of the elements from there on - is what it needs, so that what
    it stores is what the program then reads.
    """
    if isinstance(out, _VectorIterator):
        return out._owner, out._position
    raise TypeError(f"std::{name}() writes through an iterator xrdroot cannot follow back to "
                    "its container; give it the begin() of a vector.")


def _sample(first: Any, last: Any, out: Any, wanted: Any, engine: Any) -> Any:
    """``std::sample(first, last, out, n, g)``: ``n`` of the range's elements, as libc++ draws.

    libc++ walks a forward range - which is what a vector's random-access iterator arrives
    as, the narrower category converting - keeping each element when a
    ``uniform_int_distribution`` over what is still unsampled lands below the count left
    to take. A ``n`` larger than the range keeps every element.
    """
    from .random import uniform_int_distribution

    owner, start, stop = _range_span(first, last, "sample")
    at = int(start)
    unsampled = (len(owner) if stop is None else int(stop)) - at
    left = taken = min(int(wanted), unsampled)
    write, where = _write_place(out, "sample")
    while left:
        unsampled -= 1
        if int(uniform_int_distribution(0, unsampled)(engine)) < left:
            write[where] = owner[at]
            where, left = where + 1, left - 1
        at += 1
    return out + taken


def _adjacent_difference(first: Any, last: Any, out: Any) -> Any:
    """``std::adjacent_difference(first, last, out)``: the first element, then each step.

    C++'s algorithm reads the element before the one it writes, so an output that is the
    range itself - ``adjacent_difference(v.begin(), v.end(), v.begin())`` - is the idiom
    that differences a vector in place, and every element is read before it is overwritten.
    """
    owner, start, stop = _range_span(first, last, "adjacent_difference")
    values = [owner[at] for at in range(int(start), len(owner) if stop is None else int(stop))]
    write, where = _write_place(out, "adjacent_difference")
    if values:
        write[where] = values[0]
    for offset in range(1, len(values)):
        write[where + offset] = values[offset] - values[offset - 1]
    return out + len(values)


def _back_inserter(container: Any) -> Any:
    """``std::back_inserter(v)``: ``v`` itself, which the emitter appends to.

    An insert iterator names the container it grows rather than a place inside it, and the
    translator writes ``std::copy(..., std::back_inserter(v))`` as a copy into ``v``'s end
    - see :func:`xrdroot.pycxx.std.strings.transformed` - so the value a macro that hands
    one on evaluates to is the container.
    """
    return container


class _Comparator:
    """``std::less<T>`` and its kin: a comparison a container or an algorithm is handed.

    C++ spells it ``std::less<int>``, so the class is subscripted; what it answers is a
    callable of two values, which is what this kit passes a comparator as.
    """

    def __call__(self, first: Any, second: Any) -> Any:
        return _COMPARISONS[type(self).__name__](first, second)

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        return cls


#: What each comparator of ``<functional>`` computes, by the class's name.
_COMPARISONS: dict[str, Callable[[Any, Any], Any]] = {
    "less": operator.lt,
    "greater": operator.gt,
    "less_equal": operator.le,
    "greater_equal": operator.ge,
    "equal_to": operator.eq,
    "not_equal_to": operator.ne,
}


class less(_Comparator):
    """``std::less<T>``: ``a < b``."""



class greater(_Comparator):
    """``std::greater<T>``: ``a > b``."""



class less_equal(_Comparator):
    """``std::less_equal<T>``: ``a <= b``."""



class greater_equal(_Comparator):
    """``std::greater_equal<T>``: ``a >= b``."""



class equal_to(_Comparator):
    """``std::equal_to<T>``: ``a == b``."""



class not_equal_to(_Comparator):
    """``std::not_equal_to<T>``: ``a != b``."""



class _Operation:
    """``std::plus<T>`` and its kin: an operation on two values, its answer a ``T``.

    ``plus<>`` takes the type from its arguments, as Python's operators do.
    """

    #: The operation, the array function that does it to whole ranges, and C++'s ``T``.
    _apply: ClassVar[Callable[[Any, Any], Any]]
    _ufunc: ClassVar[Any] = None
    _kind: ClassVar[Any] = None

    def __call__(self, first: Any, second: Any) -> Any:
        found = type(self)._apply(first, second)
        return found if self._kind is None else self._kind(found).item()

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        held = element_type(kind) if kind else None
        if not isinstance(held, np.dtype):  # ``plus<>``, or of strings: what the values make
            return cls
        return type(cls.__name__, (cls,), {"_kind": held.type, "__module__": cls.__module__})

    @property
    def whole(self) -> tuple[Any, Any] | None:
        """The operation on arrays and the type they have to be of, where it can be had."""
        if self._ufunc is None or self._kind is None:
            return None
        return self._ufunc, np.dtype(self._kind)


class plus(_Operation):
    """``std::plus<T>``: ``a + b``."""

    _apply = operator.add
    _ufunc = np.add


class minus(_Operation):
    """``std::minus<T>``: ``a - b``."""

    _apply = operator.sub
    _ufunc = np.subtract


class multiplies(_Operation):
    """``std::multiplies<T>``: ``a * b``."""

    _apply = operator.mul
    _ufunc = np.multiply


class _Adapter:
    """``std::queue`` and ``std::stack``: a container with an end a program takes from.

    C++'s adapters hold a ``deque`` and let a program ``push`` at the back and ``pop`` at
    whichever end the adapter's own name takes from; here the values are a list. The
    constructor takes an optional container, as ``std::queue<T>(c)`` does, which is not
    said to be typed: a ``priority_queue`` reads its comparator from the same arguments.
    """

    def __init__(self, *rest: Any) -> None:
        self._items: list[Any] = []

    def push(self, value: Any) -> None:
        self._items.append(value)

    def empty(self) -> bool:
        return not self._items

    def size(self) -> int:
        return len(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)


class queue(_Adapter):
    """``std::queue<T>``: ``push`` at the back, ``pop`` from the front - first in, first out."""

    def pop(self) -> None:
        if self._items:
            self._items.pop(0)

    def front(self) -> Any:
        return self._items[0]

    def back(self) -> Any:
        return self._items[-1]

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        return cls


class stack(_Adapter):
    """``std::stack<T>``: ``push`` and ``pop`` at the top - last in, first out."""

    def pop(self) -> None:
        if self._items:
            self._items.pop()

    def top(self) -> Any:
        return self._items[-1]

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        return cls


class priority_queue(_Adapter):
    """``std::priority_queue<T>``: ``top`` is the greatest, as ``std::less`` keeps them.

    The comparator the macro gave decides: ``std::less`` - this default - puts the largest
    first, ``std::greater`` the smallest, and ``pop`` takes whichever ``top`` names.
    """

    def __init__(self, *rest: Any) -> None:
        super().__init__()
        compare = rest[0] if rest else None
        self._first = compare if callable(compare) else operator.lt

    def top(self) -> Any:
        if not self._items:
            raise IndexError("std::priority_queue::top of an empty queue")
        return max(self._items, key=functools.cmp_to_key(self._ordering))

    def _ordering(self, left: Any, right: Any) -> int:
        if self._first(left, right):
            return -1
        return 1 if self._first(right, left) else 0

    def pop(self) -> None:
        if self._items:
            self._items.remove(self.top())

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        return cls


class _Span(_span.span):
    """``std::span`` as ``std`` hands it out: the window onto someone else's elements the
    span module keeps, with the front, the iterators and the part of it a program reads
    through - members of the stand-ins' surface, since the ``std`` host is what names the
    class to a translated program."""

    __slots__ = ()

    def front(self) -> Any:
        """``front()``: the first element, which a vector's ``front`` is too."""
        return self[0]

    def begin(self) -> _VectorIterator:
        """``begin()``: an iterator at the first element, which ``*it`` reads."""
        return _VectorIterator(self, 0)

    def end(self) -> _VectorIterator:
        """``end()``: the iterator one past the last element."""
        return _VectorIterator(self, self._size)

    def subspan(self, offset: Any, count: Any = NPOS) -> _Span:
        """``subspan(offset, count)``: the window from ``offset`` on, of ``count`` elements -
        or of all that remain when the count is left open - over the same elements, which
        no span ever copied."""
        at = int(offset)
        kept = self._data[at : self._size]
        return _Span(kept, len(kept) if count >= len(kept) else int(count))


class _EnableSharedFromThis(_stdlib.enable_shared_from_this):
    """``std::enable_shared_from_this<T>``: the base a class derives from by the template's
    own name - ``struct E : std::enable_shared_from_this<E>`` - so the subscript answers
    the class itself, whatever ``T`` the declaration named: the translator drops a nested
    name's template arguments, and the one base serves every derivation the way the one
    iterator class serves every container."""

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        return cls


def _addressof(value: Any) -> Any:
    """``std::addressof(x)``: a pointer at ``x``, which is what a translated ``&x`` gives -
    the value kept in a cell that reads and writes it, since the address a program only
    dereferences is the cell - while an object is its own pointer here, as the smart
    pointers and the element pointers of this kit already are."""
    if isinstance(value, (bool, int, float, complex, np.generic, str, bytes)):
        return _cells.Cell(value)
    return value


class _Namespace:
    """``ROOT.std``: the containers, the streams, and a refusal by name for the rest of it."""
    cout = _streams.cout
    cerr = _streams.cerr
    endl = _streams.endl
    vector = TEMPLATES["vector"]
    valarray = TEMPLATES["valarray"]
    slice = _StdSlice
    gslice = gslice
    map = TEMPLATES["map"]
    pair = TEMPLATES["pair"]
    set = TEMPLATES["set"]
    list = TEMPLATES["list"]
    deque = TEMPLATES["deque"]
    multimap = TEMPLATES["multimap"]
    multiset = TEMPLATES["multiset"]
    forward_list = TEMPLATES["forward_list"]
    complex = TEMPLATES["complex"]
    atomic = TEMPLATES["atomic"]
    #: ``std::filesystem``: ``path`` and the questions a program asks of one.
    filesystem = _filesystem
    #: ``std::tie(a, b)``: an assignment of several names, distributed by the runtime.
    tie = _references.tie
    #: ``std::ignore``: the tie target that takes no value, as C++'s does.
    ignore = _references.IGNORE
    #: ``std::uintptr_t(x)`` and its kin: a conversion to a fixed-width type, as C++ spells it.
    int8_t = _Typedef("int8_t")
    int16_t = _Typedef("int16_t")
    int32_t = _Typedef("int32_t")
    int64_t = _Typedef("int64_t")
    uint8_t = _Typedef("uint8_t")
    uint16_t = _Typedef("uint16_t")
    uint32_t = _Typedef("uint32_t")
    uint64_t = _Typedef("uint64_t")
    size_t = _Typedef("size_t")
    ssize_t = _Typedef("ssize_t")
    ptrdiff_t = _Typedef("ptrdiff_t")
    intptr_t = _Typedef("intptr_t")
    uintptr_t = _Typedef("uintptr_t")
    intmax_t = _Typedef("intmax_t")
    uintmax_t = _Typedef("uintmax_t")
    #: ``std::any``: one value of any type, with ``any_cast<T>`` and ``make_any<T>`` beside it.
    any = _stdlib.AnyValue
    any_cast = _stdlib.any_cast
    make_any = _stdlib.make_any
    #: ``std::integral_constant`` and the two types a template picks a branch with.
    integral_constant = _stdlib.integral_constant
    true_type = _stdlib.true_type
    false_type = _stdlib.false_type
    #: ``std::atomic_int`` and its kin: the ``atomic<T>`` of that name.
    atomic_int = _stdlib.atomic_type("int")
    atomic_uint = _stdlib.atomic_type("unsigned int")
    atomic_long = _stdlib.atomic_type("long")
    atomic_ulong = _stdlib.atomic_type("unsigned long")
    atomic_llong = _stdlib.atomic_type("long long")
    atomic_ullong = _stdlib.atomic_type("unsigned long long")
    atomic_bool = _stdlib.atomic_type("bool")
    atomic_char = _stdlib.atomic_type("char")
    unordered_map = TEMPLATES["unordered_map"]
    unordered_set = TEMPLATES["unordered_set"]
    unordered_multimap = TEMPLATES["unordered_multimap"]
    unordered_multiset = TEMPLATES["unordered_multiset"]
    array = _ArrayTemplate()
    get = _GetTemplate()
    bitset = _bitset.bitset
    #: ``std::span<T>``: a view of what it was handed, indexed in place.
    span = _Span
    mt19937 = _random.mt19937
    random_device = _random.random_device
    default_random_engine = _random.default_random_engine
    normal_distribution = _random.normal_distribution
    uniform_real_distribution = _random.uniform_real_distribution
    uniform_int_distribution = _random.uniform_int_distribution
    exponential_distribution = _random.exponential_distribution
    bernoulli_distribution = _random.bernoulli_distribution
    poisson_distribution = _random.poisson_distribution
    string = string
    wstring = string
    string_view = string
    #: ``std::thread``: ``std.thread(f, args...)``, and ``std.thread.hardware_concurrency()``.
    thread = _threads.thread
    #: ``std::memory_order`` and its enumerators, which atomic operations accept.
    memory_order = _threads.memory_order
    memory_order_relaxed = _threads.memory_order.relaxed
    memory_order_consume = _threads.memory_order.consume
    memory_order_acquire = _threads.memory_order.acquire
    memory_order_release = _threads.memory_order.release
    memory_order_acq_rel = _threads.memory_order.acq_rel
    memory_order_seq_cst = _threads.memory_order.seq_cst
    numeric_limits = _stdlib.numeric_limits
    unique_ptr = _stdlib.smart_pointer("unique_ptr")
    shared_ptr = _stdlib.smart_pointer("shared_ptr")
    remove = staticmethod(_stdlib.remove)
    rename = staticmethod(_stdlib.rename)
    #: ``std::norm``/``conj``/``polar``: the complex answers, and the regex surface its match
    #: fills, as the stdlib wave measured them.
    norm = staticmethod(_stdlib.norm)
    conj = staticmethod(_stdlib.conj)
    polar = staticmethod(_stdlib.polar)
    smatch = _stdlib.smatch
    regex_constants = _stdlib.regex_constants
    sregex_iterator = _stdlib.sregex_iterator
    regex_iterator = _stdlib.regex_iterator
    optional = _stdlib.optional
    #: ``std::nullopt``: the empty optional the tests compare an absent one with.
    nullopt = _stdlib.nullopt
    variant = _stdlib.variant
    get_if = _stdlib.get_if
    holds_alternative = _stdlib.holds_alternative
    bad_any_cast = _stdlib.bad_any_cast
    bad_optional_access = _stdlib.bad_optional_access
    bad_variant_access = _stdlib.bad_variant_access
    #: ``std::binary_function``/``unary_function``: the typedefs an older functor derives from.
    binary_function = _stdlib.binary_function
    unary_function = _stdlib.unary_function
    #: ``std::allocator<T>``, ``std::hash<T>``, ``std::char_traits<char>``: one class an instance
    #: of a template is, since nothing of their arithmetic is observable in a macro.
    allocator = _stdlib.allocator
    hash = _stdlib.hash
    char_traits = _stdlib.char_traits
    #: ``std::basic_string<char>`` and ``std::initializer_list<T>``: Python's ``str`` and ``list``.
    basic_string = _stdlib.basic_string
    initializer_list = _stdlib.initializer_list
    #: ``std::tuple<Ts...>``: the values in order, read by ``std::get``.
    tuple = _stdlib.tuple_type
    #: ``std::auto_ptr<T>``: the pointer it holds, as ``std::unique_ptr`` is here.
    auto_ptr = _stdlib.auto_ptr
    terminate = staticmethod(_stdlib.terminate)
    bad_alloc = _stdlib.bad_alloc
    strerror = staticmethod(_stdlib.strerror)
    #: The iterator categories ``std::iterator_traits`` names.
    input_iterator_tag = _stdlib.input_iterator_tag
    output_iterator_tag = _stdlib.output_iterator_tag
    forward_iterator_tag = _stdlib.forward_iterator_tag
    bidirectional_iterator_tag = _stdlib.bidirectional_iterator_tag
    random_access_iterator_tag = _stdlib.random_access_iterator_tag
    reverse_iterator = _stdlib.reverse_iterator
    enable_shared_from_this = _EnableSharedFromThis
    #: ``std::addressof(x)``: the pointer at ``x``, which here is what ``&x`` gives.
    addressof = staticmethod(_addressof)
    cv_status = _stdlib.cv_status
    max_align_t = _stdlib.max_align_t
    align_val_t = _stdlib.align_val_t
    placeholders = _stdlib.placeholders
    bind = staticmethod(_stdlib.bind)
    #: ``std::cin``, and the stream classes a macro names: the readers ``istreams`` has.
    cin = _streams.cin
    #: ``std::istream``: the reader ``istreams`` has, which ``std::cin`` is one of.
    istream = _istreams.istream
    ifstream = _istreams.ifstream
    istringstream = _istreams.istringstream
    istream_iterator = _istreams.istream_iterator
    #: ``std::experimental`` and ``std::chrono_literals``: namespaces whose members a
    #: macro names - ``std::experimental::simd``, ``using namespace std::chrono_literals``.
    experimental = _stdlib.experimental
    chrono_literals = _stdlib.chrono_literals
    ios_base = _streams.ios_base
    #: ``std::type_info``, ``std::type_index`` and ``std::bad_typeid``: a type's identity,
    #: the map key over one, and what ``typeid(*p)`` of a null pointer raises.
    type_info = _typeinfo.type_info
    type_index = _typeinfo.type_index
    function = _stdlib.function
    labs = staticmethod(_stdlib.labs)
    llabs = staticmethod(_stdlib.llabs)
    div = staticmethod(_stdlib.div)
    div_t = _stdlib.div_t
    ldiv = staticmethod(_stdlib.ldiv)
    ldiv_t = _stdlib.ldiv_t
    lldiv = staticmethod(_stdlib.lldiv)
    lldiv_t = _stdlib.lldiv_t
    byte = _stdlib.byte
    to_integer = _stdlib.to_integer
    bad_typeid = _typeinfo.bad_typeid
    iostream = _streams.iostream
    fstream = _streams.fstream
    ends = _streams.ends
    ws = _streams.ws
    quoted = staticmethod(_streams.quoted)
    hexfloat = _streams.hexfloat
    streambuf = _streams.streambuf
    streampos = _streams.streampos
    streamsize = _streams.streamsize
    istreambuf_iterator = _streams.istreambuf_iterator
    ostream_iterator = _streams.ostream_iterator
    #: ``std::regex``, ``std::regex_search`` and ``std::regex_replace``: Python's ``re``.
    regex = _stdlib.regex
    regex_search = staticmethod(_stdlib.regex_search)
    regex_match = staticmethod(_stdlib.regex_match)
    regex_replace = staticmethod(_stdlib.regex_replace)
    #: ``std::iterator<...>``: the typedefs an iterator derives from.
    iterator = _stdlib.iterator
    random_access_iterator = _stdlib.random_access_iterator
    #: ``std::nano`` and its kin: the ``std::ratio`` a duration scales by.
    nano = _stdlib.nano
    micro = _stdlib.micro
    milli = _stdlib.milli
    kilo = _stdlib.kilo
    #: ``std::underlying_type_t<T>``: the integer a scoped enumeration is held as.
    underlying_type_t = _stdlib.underlying_type_t
    #: libc++'s spelling of ``shared_ptr``, which a header a macro includes names - read by
    #: name because Python mangles a class body's double underscore.
    __shared_ptr = getattr(_stdlib, "__shared_ptr")
    #: ``std::queue``, ``std::stack`` and ``std::priority_queue``: an end to take from.
    queue = queue
    stack = stack
    priority_queue = priority_queue
    advance = staticmethod(advance)
    less = less
    greater = greater
    less_equal = less_equal
    greater_equal = greater_equal
    equal_to = equal_to
    not_equal_to = not_equal_to
    plus = plus
    minus = minus
    multiplies = multiplies
    distance = staticmethod(_distance)
    count = staticmethod(_count)
    make_tuple = staticmethod(_make_tuple)
    make_pair = staticmethod(_make_pair)
    forward_as_tuple = staticmethod(_stdlib.forward_as_tuple)
    #: ``std::piecewise_construct``: the tag that says a pair is built from two tuples.
    piecewise_construct = _stdlib._Tag("piecewise_construct")
    rand = staticmethod(_stdlib.rand)
    srand = staticmethod(_stdlib.srand)
    shuffle = staticmethod(_shuffle)
    fill = staticmethod(_fill)
    generate = staticmethod(_generate)
    next_permutation = staticmethod(_next_permutation)
    sample = staticmethod(_sample)
    adjacent_difference = staticmethod(_adjacent_difference)
    back_inserter = staticmethod(_back_inserter)

    def __repr__(self) -> str:
        return "<namespace std>"

    @property
    def ofstream(self) -> Any:
        """``std::ofstream``: the translator's, which writes as C++'s streams write."""
        from .streams import ofstream

        return ofstream

    @staticmethod
    def move(value: Any) -> Any:
        """``std::move``: the object itself, which handing it on gives away in Python too."""
        return value

    forward = staticmethod(_stdlib.forward)

    #: ``std::static_pointer_cast<T>(p)`` and its two kin: the pointer itself, since a
    #: pointer here is the object it points at.
    static_pointer_cast = _PointerCast()
    dynamic_pointer_cast = _PointerCast()
    const_pointer_cast = _PointerCast()

    def __getattr__(self, name: str) -> Any:
        """The streams' other names - ``std.ostream``, ``std.ostringstream``, ``std.setw`` -
        the inline namespaces the two standard libraries put the same classes in, or a
        refusal by name."""
        from . import streams

        if name in INLINE_NAMESPACES:
            return _InlineNamespace(self)
        if name in STREAM_NAMES:
            return getattr(streams, name)
        raise AttributeError(
            f"std::{name} is not a name of the C++ standard library this runtime keeps"
        )


class _InlineNamespace:
    """``std::__cxx11`` and ``std::__1``: the inline namespaces the two standard libraries
    put the same classes in, which name what ``std`` itself names - a program written
    against one translates as a program written against the other."""

    def __init__(self, outer: _Namespace) -> None:
        self._outer = outer

    def __getattr__(self, name: str) -> Any:
        return getattr(self._outer, name)


#: The implementation's own inline-namespace spellings: libstdc++'s ``std::__cxx11``
#: and libc++'s ``std::__1``, which every class the library has also lives in.
INLINE_NAMESPACES = frozenset({"__cxx11", "__1"})


#: The names of :mod:`.streams` ``std`` has, besides the two its class holds itself.
STREAM_NAMES = frozenset({"ostream", "ostringstream", "clog", "flush", "fixed", "scientific",
                          "setw", "setprecision", "setfill", "left", "right", "boolalpha", "ios",
                          "hex", "dec", "oct", "ostream_iterator"})  # fmt: skip

#: ``ROOT.std``.
std = _Namespace()


def is_vector(value: Any) -> bool:
    """Is this one of the ``std::vector`` classes here?"""
    return isinstance(value, (_Vector, _ObjectVector))


def is_set(value: Any) -> bool:
    """Is this one of the ``std::set`` classes here?"""
    return isinstance(value, _Set)


def is_map(value: Any) -> bool:
    """Is this one of the ``std::map`` classes here - ordered, hashed or multi?"""
    return isinstance(value, (_Map, _MultiMap))
