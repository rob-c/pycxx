"""Explicitly registered C++ interfaces, bound on the first call for each argument type."""

from __future__ import annotations

import ctypes as ct
import re
import tempfile
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .arguments import Argument, argument
from .bridge import Reply, compile_call, wrapper
from .dictionary import Declaration, Dictionary

#: A template argument may be a qualified type, a nested instantiation or an integer.
_TEMPLATE = re.compile(r"[\w: ,<>&*+\-]+", re.ASCII)
#: Class declarations whose names are constructor expressions.
_RECORDS = {"class_decl", "struct_decl", "class_template", "union_decl"}
#: Values which can be read directly rather than called.
_VALUES = {"field_decl", "var_decl", "enum_constant_decl"}


def _template(value: Any) -> str:
    if isinstance(value, Symbol):
        return value.cpp_name
    if value is int:
        return "int"
    if value is float:
        return "double"
    if value is bool:
        return "bool"
    name = str(value)
    if not _TEMPLATE.fullmatch(name):
        raise ValueError(f"Invalid C++ template argument {name!r}.")
    return name


@dataclass(frozen=True, eq=False)
class Pointer:
    """A borrowed address keeps its owner alive. Only a C++ call can supply an address."""

    cpp_type: str
    address: int
    _session: Session
    _dictionary: Dictionary
    _owner: Any

    @property
    def contents(self) -> Any:
        """Read a scalar or borrow a class instance, preserving const qualification."""
        if not self.address:
            raise ReferenceError("Cannot dereference a null C++ pointer.")
        return self._session._call(self._dictionary, "*{0}", (self,))

    def __bool__(self) -> bool:
        return bool(self.address)


def pointer(obj: Object) -> Pointer:
    """Pass the address of a bound instance rather than the lvalue itself."""
    return Pointer(obj.cpp_type, obj.address, obj._session, obj._dictionary, obj)


def _dispose(release: Any, address: int, library: Any) -> None:
    """Retain the shared object containing the destructor until it has run."""
    release(address)


class Object:
    """A constructed value owns its C++ allocation. Subobject references keep the parent."""

    def __init__(
        self, session: Session, dictionary: Dictionary, result: Reply, owners: Any
    ) -> None:
        self._session = session
        self._dictionary = dictionary
        self._owners = owners
        self._type: str = result.type.decode()
        self._address: int = result.address

    @property
    def cpp_type(self) -> str:
        return self._type

    @property
    def address(self) -> int:
        return self._address

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        base = self.cpp_type.removeprefix("const ").partition("<")[0]
        key = self._session._member(base, name)
        return self._session._symbol(key, name, self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        elif name.isidentifier() and name not in {"address", "cpp_type"}:
            self._session._call(self._dictionary, f"{{0}}.{name} = {{1}}", (self, value))
        else:
            raise AttributeError(name)


class Symbol:
    """Namespace, function or class, possibly with explicit template arguments."""

    def __init__(
        self,
        session: Session,
        key: str,
        name: str,
        owner: Object | None = None,
    ) -> None:
        self._session, self._key, self.cpp_name, self._owner = session, key, name, owner

    def __dir__(self) -> list[str]:
        prefix = self._key + "::" if self._key else ""
        return sorted(
            {k[len(prefix) :].split("::")[0] for k in self._session._names if k.startswith(prefix)}
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        key = self._key + "::" + name if self._key else name
        qualified = self.cpp_name + "::" + name if self.cpp_name else name
        return self._session._symbol(key, qualified)

    def __getitem__(self, arguments: Any) -> Symbol:
        args = arguments if isinstance(arguments, tuple) else (arguments,)
        name = self.cpp_name + "<" + ", ".join(map(_template, args)) + ">"
        return Symbol(self._session, self._key, name, self._owner)

    def __call__(self, *args: Any) -> Any:
        dictionary, entry = self._session._names[self._key]
        owner = (self._owner,) if self._owner is not None else ()
        values = owner + args
        params = ", ".join("{" + str(i) + "}" for i in range(len(owner), len(values)))
        expr = ("{0}." if owner else "") + self.cpp_name + "(" + params + ")"
        return self._session._call(dictionary, expr, values, entry.kind in _RECORDS)


class Session:
    """A private symbol table. Only trusted code should be registered or evaluated."""

    def __init__(self, *, compiler: str = "clang++") -> None:
        self.compiler = compiler
        self._directory = tempfile.TemporaryDirectory(prefix="pycxx-")
        weakref.finalize(self, self._directory.cleanup)
        self._path = Path(self._directory.name)
        self._lock = threading.RLock()
        self._names: dict[str, tuple[Dictionary, Declaration]] = {}
        self._entries: list[Dictionary] = []
        self._calls: dict[tuple[Path, str], Any] = {}

    @property
    def gbl(self) -> Symbol:
        return Symbol(self, "", "")

    def register(self, source: Dictionary | Path | str) -> Dictionary:
        """Register metadata only. Conflicting names fail before the table changes."""
        item = source if isinstance(source, Dictionary) else Dictionary.read(source)
        with self._lock:
            if item in self._entries:
                return item
            pending: dict[str, tuple[Dictionary, Declaration]] = {}
            for entry in item.declarations:
                previous = self._names.get(entry.name)
                if previous and not (entry.kind == previous[1].kind == "namespace"):
                    raise ValueError(f"Another dictionary already declares {entry.name}.")
                pending.setdefault(entry.name, (item, entry))
            self._entries.append(item)
            self._names.update(pending)
        return item

    def include(
        self,
        header: str | Path,
        library: str | Path | None = None,
        *,
        flags: tuple[str, ...] = (),
    ) -> Dictionary:
        """Index a header and optionally link to its implementation on first use."""
        item = Dictionary.generate(header, library, compiler=self.compiler, flags=flags)
        return self.register(item)

    def declare(self, source: str, *, flags: tuple[str, ...] = ()) -> Dictionary:
        """Make an in-memory header available for the lifetime of the session."""
        with self._lock:
            path = self._path / f"unit{len(self._entries)}.hpp"
            path.write_text(source, encoding="utf-8")
            return self.include(path, flags=flags)

    def describe(self, name: str) -> tuple[Declaration, ...]:
        return tuple(d for item in self._entries for d in item.describe(name))

    def _member(self, base: str, name: str) -> str:
        """Use the dictionary for the member kind. C++ checks visibility and ambiguity."""
        search, seen = [base], set()
        while search:
            cls = search.pop()
            if cls in seen:
                continue
            seen.add(cls)
            if f"{cls}::{name}" in self._names:
                return f"{cls}::{name}"
            for entry in self.describe(cls):
                if entry.kind == "cxx_base_specifier" and entry.name.rpartition("::")[0] == cls:
                    search.append(entry.spelling.partition("<")[0])
        raise AttributeError(f"No registered C++ member named {base}::{name}.")

    def _symbol(self, key: str, name: str, owner: Object | None = None) -> Any:
        if key not in self._names:
            raise AttributeError(f"No registered C++ declaration named {key}.")
        dictionary, entry = self._names[key]
        if entry.kind in _VALUES:
            if owner is not None:
                return self._call(dictionary, "{0}." + name, (owner,))
            return self._call(dictionary, name, ())
        return Symbol(self, key, name, owner)

    def _call(
        self,
        dictionary: Dictionary,
        expression: str,
        values: tuple[Any, ...],
        construct: bool = False,
    ) -> Any:
        for value in values:
            if isinstance(value, (Object, Pointer)) and value._session is not self:
                raise TypeError("C++ objects cannot cross native sessions with different layouts.")
        args = tuple(argument(v, i) for i, v in enumerate(values))
        code = wrapper(expression.format(*(a.expression for a in args)), construct)
        key = dictionary.header, code
        with self._lock:
            if key not in self._calls:
                self._calls[key] = compile_call(
                    self.compiler,
                    self._path,
                    len(self._calls),
                    dictionary,
                    code,
                )
            function = self._calls[key]
        result = Reply()
        slots = (ct.c_void_p * len(args))(*(a.address for a in args))
        function(ct.byref(result), slots)
        return self._result(dictionary, result, function, args)

    def _result(
        self,
        dictionary: Dictionary,
        result: Reply,
        function: Any,
        args: tuple[Argument, ...],
    ) -> Any:
        if result.kind == b"e":
            raise RuntimeError(result.error.decode(errors="replace"))
        if result.kind == b"s":
            try:
                return ct.string_at(result.address, result.natural).decode()
            finally:
                result.release(result.address)
        if result.kind == b"p":
            return Pointer(result.type.decode(), result.address or 0, self, dictionary, args)
        if result.kind in (b"o", b"r"):
            obj = Object(self, dictionary, result, args)
            if result.release:
                weakref.finalize(obj, _dispose, result.release, result.address, function)
            return obj
        return {
            b"v": None,
            b"b": bool(result.integer),
            b"i": result.integer,
            b"u": result.natural,
            b"f": result.real,
        }[result.kind]
