"""Explicitly registered C++ interfaces, bound on the first call for each argument type."""

from __future__ import annotations

import ctypes as ct
import re
import tempfile
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .arguments import Argument, argument
from .bridge import CompilationError, NativeError, Reply, build_library, compile_call, wrapper
from .containers import container, typed_value
from .dictionary import Declaration, Dictionary
from .operators import operators

#: A template argument may be a qualified type, a nested instantiation or an integer.
_TEMPLATE = re.compile(r"[\w: ,<>&*+\-]+", re.ASCII)
#: Class declarations whose names are constructor expressions.
_RECORDS = {"class_decl", "struct_decl", "class_template", "union_decl"}
#: Values which can be read directly rather than called.
_VALUES = {"field_decl", "var_decl", "enum_constant_decl"}


def _prototype(text: str) -> str:
    """Inline ABI namespaces and string typedefs vary between standard libraries."""
    text = re.sub(r"std::__\w+::", "std::", text)
    text = "".join(text.split())
    return re.sub(
        r"std::basic_string<char(?:,std::char_traits<char>,std::allocator<char>)?>",
        "std::string",
        text,
    )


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


def _params(start: int, stop: int) -> str:
    return ", ".join("{" + str(i) + "}" for i in range(start, stop))


@operators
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
        if not self._address:
            raise ReferenceError("A borrowed virtual method argument has expired.")
        return self._address

    @property
    def _cxx_size_(self) -> int:
        return self._session.sizeof(self.cpp_type)

    def __dir__(self) -> list[str]:
        base = self.cpp_type.removeprefix("const ").partition("<")[0]
        return sorted(set(super().__dir__()) | self._session._members(base))

    def __call__(self, *args: Any) -> Any:
        expr = "({0})(" + _params(1, len(args) + 1) + ")"
        return self._session._call(self._dictionary, expr, (self, *args))

    def __getitem__(self, index: Any) -> Any:
        return self._session._call(self._dictionary, "({0})[{1}]", (self, index))

    def __setitem__(self, index: Any, value: Any) -> None:
        self._session._call(self._dictionary, "(void)(({0})[{1}] = {2})", (self, index, value))

    def __bool__(self) -> bool:
        return bool(self._session._call(self._dictionary, "pycxx_bridge::truth({0})", (self,)))

    def __int__(self) -> int:
        return int(self._session._call(self._dictionary, "static_cast<long long>({0})", (self,)))

    def __float__(self) -> float:
        return float(self._session._call(self._dictionary, "static_cast<double>({0})", (self,)))

    def __eq__(self, other: object) -> bool:
        if other is None:
            return False
        try:
            return bool(self._session._call(self._dictionary, "({0}) == ({1})", (self, other)))
        except CompilationError:
            return self is other

    def __ne__(self, other: object) -> bool:
        if other is None:
            return True
        try:
            return bool(self._session._call(self._dictionary, "({0}) != ({1})", (self, other)))
        except CompilationError:
            return self is not other

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        base = self.cpp_type.removeprefix("const ").partition("<")[0]
        key = self._session._member(base, name)
        return self._session._symbol(key, name, self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        elif "_session" not in vars(self) or (
            type(self) is not Object and name not in self._session._members(self.cpp_type)
        ):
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
        self._selection: Declaration | None = None

    @property
    def _cxx_size_(self) -> int:
        return self._session.sizeof(self.cpp_name)

    @property
    def __cpp_name__(self) -> str:
        return self.cpp_name

    @property
    def _spelled(self) -> str:
        return self.cpp_name

    def __mro_entries__(self, bases: tuple[Any, ...]) -> tuple[type, ...]:
        from .inheritance import python_base

        for base in bases:
            if isinstance(base, Symbol) and base._session is not self._session:
                raise TypeError("Native bases cannot cross sessions.")
        return (python_base(self),)

    def __overload__(self, signature: str, const: bool | None = None) -> Symbol:
        """Select by parameter types and optionally by the cv qualification of the receiver."""
        matches = [
            d
            for d in self._session.describe(self._key)
            if d.name == self._key
            and d.kind in {"function_decl", "cxx_method"}
            and _prototype(",".join(d.parameters)) == _prototype(signature)
            and (const is None or d.constant == const)
        ]
        if len(matches) != 1:
            raise LookupError(f"No unique {self._key} overload matches ({signature}).")
        result = Symbol(self._session, self._key, self.cpp_name, self._owner)
        result._selection = matches[0]
        return result

    def _selected(self, d: Declaration, params: str) -> str:
        args = ", ".join(d.parameters)
        if d.kind == "cxx_method" and not d.static:
            base = self._key.rpartition("::")[0]
            cv = " const" if d.constant else ""
            kind = f"{d.result} ({base}::*)({args}){cv}"
            return f"({{0}}.*static_cast<{kind}>(&{self._key}))({params})"
        return f"(static_cast<{d.result} (*)({args})>(&{self._key}))({params})"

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
        params = _params(len(owner), len(values))
        expr = ("{0}." if owner else "") + self.cpp_name + "(" + params + ")"
        target = self._key
        if entry.kind in _RECORDS:
            target += "::" + self._key.rpartition("::")[2]
        candidates = [d for d in dictionary.describe(target) if d.name == target]
        if self._selection:
            expr = self._selected(self._selection, params)
            candidates = [self._selection]
        viable = [d.parameters for d in candidates if len(d.parameters) >= len(args)]
        hints = tuple("" for _ in owner)
        for i in range(len(args)):
            choices = {row[i] for row in viable}
            hints += (choices.pop() if len(choices) == 1 else "",)
        return self._session._call(dictionary, expr, values, entry.kind in _RECORDS, hints)


class Session:
    """A private symbol table. Only trusted code should be registered or evaluated."""

    def __init__(self, *, compiler: str = "clang++") -> None:
        self.compiler = compiler
        self._directory = tempfile.TemporaryDirectory(prefix="pycxx-")
        weakref.finalize(self, self._directory.cleanup)
        self._path = Path(self._directory.name)
        self._lock = threading.RLock()
        self._pending = threading.local()
        self._errors: dict[str, type[NativeError]] = {}
        self._bases: dict[str, type] = {}
        self._derived: dict[str, tuple[str, tuple[str, ...], Dictionary]] = {}
        self._names: dict[str, tuple[Dictionary, Declaration]] = {}
        self._entries: list[Dictionary] = []
        self._units: list[Dictionary] = []
        self._calls: dict[tuple[Path, str], Any] = {}

    @property
    def gbl(self) -> Symbol:
        return Symbol(self, "", "")

    @property
    def dictionaries(self) -> tuple[Dictionary, ...]:
        """Expose the active indexes for inspection or compilation by a binding client."""
        with self._lock:
            return tuple(self._entries)

    def register(self, source: Dictionary | Path | str) -> Dictionary:
        """Register metadata only. Conflicting names fail before the table changes."""
        item = source if isinstance(source, Dictionary) else Dictionary.read(source)
        with self._lock:
            if item in self._entries:
                return item
            self._install(item, None)
        return item

    def _install(self, item: Dictionary, replaces: Dictionary | None) -> None:
        """Only publish an extended header after checking every name against other libraries."""
        pending: dict[str, tuple[Dictionary, Declaration]] = {}
        for entry in item.declarations:
            previous = self._names.get(entry.name)
            if (
                previous
                and previous[0] is not replaces
                and not (entry.kind == previous[1].kind == "namespace")
            ):
                raise ValueError(f"Another dictionary already declares {entry.name}.")
            pending.setdefault(entry.name, (item, entry))
        if replaces is not None:
            self._entries.remove(replaces)
            self._names = {k: v for k, v in self._names.items() if v[0] is not replaces}
        self._entries.append(item)
        self._names.update(pending)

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

    def import_module(
        self, path: str | Path, library: str | Path | None = None, *, flags: tuple[str, ...] = ()
    ) -> Dictionary:
        """Load a compatible Clang module, leaving calls and linking until first use."""
        item = Dictionary.from_module(path, library, compiler=self.compiler, flags=flags)
        return self.register(item)

    def declare(
        self,
        source: str,
        *,
        flags: tuple[str, ...] = (),
        validate: Callable[[Dictionary], object] | None = None,
    ) -> Dictionary:
        """Extend this session's declarations. A failed parse leaves existing bindings valid."""
        with self._lock:
            previous = self._units[-1] if self._units else None
            if previous is not None:
                previous.verify()
                if flags and flags != previous.flags:
                    raise ValueError("Use the same compiler flags for declarations in a session.")
                flags = previous.flags
                source = previous.header.read_text(encoding="utf-8") + "\n" + source
            path = self._path / f"unit{len(self._units)}.hpp"
            path.write_text(source, encoding="utf-8")
            item = Dictionary.generate(path, compiler=self.compiler, flags=flags)
            if validate is not None:
                validate(item)
            self._install(item, previous)
            self._units.append(item)
            return item

    def compile_dictionary(self, item: Dictionary, path: str | Path) -> Path:
        """Bundle reflection and the call signatures exercised so far into a shared library."""
        with self._lock:
            if item not in self._entries:
                raise ValueError("Register the dictionary before compiling its calls.")
            headers = {item.header}
            if self._units and item == self._units[-1]:
                headers.update(unit.header for unit in self._units)
            codes = list(dict.fromkeys(code for header, code in self._calls if header in headers))
            output = Path(path).resolve()
            build_library(self.compiler, self._path, item, codes, output)
            return output

    def evaluate(self, expression: str, *, dictionary: Dictionary | None = None) -> Any:
        """Compile a trusted expression with the same C++ mode as the header."""
        if not self._entries:
            self.declare("")
        selected = dictionary or self._entries[-1]
        return self._execute(selected, wrapper(expression, False), ())

    def dynamic_type(self, obj: Object) -> str:
        """Ask C++ RTTI for the dynamic type visible through this reference."""
        return str(self._call(obj._dictionary, "pycxx_bridge::dynamic_name({0})", (obj,)))

    def dynamic_cast(self, target: Symbol, obj: Object) -> Pointer:
        """A failed checked downcast returns a typed null pointer."""
        if target._session is not self:
            raise TypeError("The cast target belongs to another native session.")
        expr = f"dynamic_cast<{target.cpp_name} *>(std::addressof({{0}}))"
        result: Pointer = self._call(obj._dictionary, expr, (obj,))
        return result

    def sizeof(self, name: str) -> int:
        key = name.removeprefix("const ").partition("<")[0]
        if key in self._derived:
            prefix, _, item = self._derived[key]
            code = prefix + wrapper(f"sizeof({name})", False)
            return int(self._execute(item, code, ()))
        dictionary, entry = self._names[key]
        if entry.size is not None:
            return entry.size
        return int(self.evaluate(f"sizeof({name})", dictionary=dictionary))

    def _hierarchy(self, base: str) -> list[str]:
        search, seen = [base], []
        while search:
            cls = search.pop()
            if cls in seen:
                continue
            seen.append(cls)
            if cls in self._derived:
                search.extend(reversed(self._derived[cls][1]))
            for entry in self.describe(cls):
                if entry.kind == "cxx_base_specifier" and entry.name.rpartition("::")[0] == cls:
                    search.append(entry.spelling.partition("<")[0])
        return seen

    def exception_type(self, name: str) -> type[NativeError]:
        """A typed except clause can catch a named exception, including its known subclasses."""
        if not name:
            return NativeError
        with self._lock:
            if name not in self._errors:
                bases = tuple(
                    self.exception_type(entry.spelling)
                    for entry in self.describe(name)
                    if entry.kind == "cxx_base_specifier" and entry.name.rpartition("::")[0] == name
                )
                self._errors[name] = type(
                    name.rpartition("::")[2], bases or (NativeError,), {"cpp_type": name}
                )
            return self._errors[name]

    def _members(self, base: str) -> set[str]:
        return {
            d.name.rpartition("::")[2]
            for cls in self._hierarchy(base)
            for d in self.describe(cls)
            if d.name.rpartition("::")[0] == cls and d.access == "public"
        }

    def describe(self, name: str) -> tuple[Declaration, ...]:
        return tuple(d for item in self._entries for d in item.describe(name))

    def _member(self, base: str, name: str) -> str:
        """Use the dictionary for the member kind. C++ checks visibility and ambiguity."""
        for cls in self._hierarchy(base):
            if f"{cls}::{name}" in self._names:
                return f"{cls}::{name}"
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

    def _argument(self, value: Any, index: int, hint: str, item: Dictionary) -> Argument:
        if isinstance(value, (list, tuple, range, dict, set, frozenset)) or typed_value(
            value, hint
        ):
            return container(value, index, hint)
        if callable(value) and not isinstance(value, Object):
            from .callbacks import callable_argument

            return callable_argument(value, index, hint, self, item)
        return argument(value, index)

    def _call(
        self,
        dictionary: Dictionary,
        expression: str,
        values: tuple[Any, ...],
        construct: bool = False,
        hints: tuple[str, ...] = (),
    ) -> Any:
        for value in values:
            if isinstance(value, (Object, Pointer)) and value._session is not self:
                raise TypeError("C++ objects cannot cross native sessions with different layouts.")
        args = tuple(
            self._argument(v, i, hints[i] if hints else "", dictionary)
            for i, v in enumerate(values)
        )
        # Multiple inheritance needs the generated complete type at every call site.
        definitions = dict.fromkeys(
            self._derived[v.cpp_type][0]
            for v in values
            if isinstance(v, (Object, Pointer)) and v.cpp_type in self._derived
        )
        code = "".join(definitions) + wrapper(
            expression.format(*(a.expression for a in args)),
            construct,
            "".join(a.setup for a in args),
        )
        return self._execute(dictionary, code, args)

    def _execute(self, dictionary: Dictionary, code: str, args: tuple[Argument, ...]) -> Any:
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
        previous = getattr(self._pending, "storage", None)
        retained: list[Any] = []
        self._pending.storage = retained
        try:
            function(ct.byref(result), slots)
        finally:
            self._pending.storage = previous
        raised = getattr(self._pending, "error", None)
        if raised is not None:
            del self._pending.error
            if result.release:
                result.release(result.address)
            raise raised
        if retained and result.kind in (b"p", b"r", b"l", b"t", b"d", b"k"):
            args += (Argument("", None, retained),)
        return self._result(dictionary, result, function, args)

    def _result(
        self,
        dictionary: Dictionary,
        result: Reply,
        function: Any,
        args: tuple[Argument, ...],
    ) -> Any:
        if result.kind == b"e":
            kind = result.type.decode(errors="replace") if result.type else ""
            raise self.exception_type(kind)(result.error.decode(errors="replace"))
        if result.kind in (b"l", b"t", b"d", b"k"):
            try:
                data = ct.cast(result.address, ct.POINTER(ct.POINTER(Reply)))[0]
                items = []
                for i in range(result.natural):
                    child = Reply.from_buffer_copy(data[i])
                    data[i].release = type(child.release)()
                    items.append(self._result(dictionary, child, function, args))
                return {b"l": list, b"t": tuple, b"d": dict, b"k": set}[result.kind](items)
            finally:
                result.release(result.address)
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
