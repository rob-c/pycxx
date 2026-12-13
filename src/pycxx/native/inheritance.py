"""C++ virtual dispatch to Python through per-instance, strongly retained callback slots."""

from __future__ import annotations

import ctypes as ct
import hashlib
import weakref
from typing import Any

from .arguments import Argument, argument
from .bridge import boundary
from .dictionary import Declaration
from .session import Object, Symbol, _params

#: Each entry has the same by-value representation on both sides of the callback.
_SCALARS: dict[str, Any] = {
    "bool": ct.c_bool,
    "char": ct.c_char,
    "signed char": ct.c_byte,
    "unsigned char": ct.c_ubyte,
    "short": ct.c_short,
    "unsigned short": ct.c_ushort,
    "int": ct.c_int,
    "unsigned int": ct.c_uint,
    "long": ct.c_long,
    "unsigned long": ct.c_ulong,
    "long long": ct.c_longlong,
    "unsigned long long": ct.c_ulonglong,
    "float": ct.c_float,
    "double": ct.c_double,
}


def _virtuals(symbol: Symbol) -> list[Declaration]:
    methods: dict[tuple[str, tuple[str, ...], bool], Declaration] = {}
    for cls in symbol._session._hierarchy(symbol._key):
        for entry in symbol._session.describe(cls):
            owner, _, name = entry.name.rpartition("::")
            if owner == cls and entry.virtual:
                methods.setdefault((name, entry.parameters, entry.constant), entry)
    return list(methods.values())


def _callback(instance: Object, method: Declaration, symbol: Symbol) -> Argument:
    name = method.name.rpartition("::")[2]
    if method.final or "noexcept" in method.spelling:
        raise TypeError(f"Cannot override final or noexcept C++ method {method.name} in Python.")
    returns = method.result != "void"
    try:
        params = [_SCALARS[t] for t in method.parameters]
        if returns:
            params.append(ct.POINTER(_SCALARS[method.result]))
    except KeyError as exc:
        raise TypeError(
            f"Unsupported virtual callback type {exc.args[0]} in {method.name}."
        ) from exc

    target = weakref.ref(instance)
    pending = symbol._session._pending

    def call(*args: Any) -> int:
        try:
            obj = target()
            if obj is None:
                raise ReferenceError("The Python override has expired.")
            value = getattr(obj, name)(*(args[:-1] if returns else args))
            if returns:
                args[-1][0] = value
            return 1
        except BaseException as error:
            pending.error = error
            return 0

    callback = ct.CFUNCTYPE(ct.c_int, *params)(call)
    return Argument("", ct.cast(callback, ct.c_void_p).value, callback)


def _override(index: int, method: Declaration) -> str:
    name = method.name.rpartition("::")[2]
    types = list(method.parameters)
    args = [f"a{i}" for i in range(len(types))]
    params = ", ".join(f"{t} {a}" for t, a in zip(types, args, strict=True))
    cv = " const" if method.constant else ""
    local, done = "", ""
    if method.result != "void":
        types.append(method.result + "*")
        args.append("&value")
        local, done = method.result + " value{};", "return value;"
    return f"""
        using Callback{index} = int (*)({", ".join(types)});
        Callback{index} cb{index} = nullptr;
        {method.result} {name}({params}){cv} override {{
            {local}
            if (!cb{index} || !cb{index}({", ".join(args)}))
                throw std::runtime_error("Python virtual method {name} failed.");
            {done}
        }}
    """


def _construct(
    symbol: Symbol, obj: Object, args: tuple[Any, ...], methods: list[Declaration]
) -> None:
    session = symbol._session
    dictionary, _ = session._names[symbol._key]
    values = tuple(argument(v, i) for i, v in enumerate(args))
    if any(getattr(v, "_session", session) is not session for v in args):
        raise TypeError("Constructor arguments cannot cross native sessions.")
    callbacks = tuple(_callback(obj, d, symbol) for d in methods)
    body = "".join(_override(i, d) for i, d in enumerate(methods))
    ident = hashlib.sha256((symbol.cpp_name + body).encode()).hexdigest()[:20]
    name = "PyCXXDerived_" + ident
    prefix = f"""
    #ifndef {name}_defined
    #define {name}_defined
    struct {name} final : {symbol.cpp_name} {{
        using Base = {symbol.cpp_name};
        using Base::Base;
        {body}
    }};
    #endif
    """
    params = ", ".join(v.expression for v in values)
    init = f"auto value = std::make_unique<{name}>({params});\n"
    for i in range(len(methods)):
        start = f"value->cb{i} = reinterpret_cast<{name}::Callback{i}>"
        init += f"{start}(args[{i + len(values)}]);\n"
    init += f"""
        auto *base = static_cast<{symbol.cpp_name} *>(value.get());
        result->type = pycxx_bridge::name<{symbol.cpp_name}>();
        result->kind = 'o';
        result->address = base;
        result->release = [](const void *p) {{
            delete static_cast<const {name} *>(static_cast<const {symbol.cpp_name} *>(p));
        }};
        value.release();
    """
    owned = session._execute(dictionary, prefix + boundary(init), values + callbacks)
    obj._session, obj._dictionary = session, dictionary
    obj._type, obj._address, obj._owners = owned.cpp_type, owned.address, owned


def _qualified(symbol: Symbol, method: str) -> Any:
    def invoke(obj: Object, *args: Any) -> Any:
        name = f"{{0}}.{symbol.cpp_name}::{method}"
        expr = name + "(" + _params(1, len(args) + 1) + ")"
        return obj._session._call(obj._dictionary, expr, (obj, *args))

    return invoke


def python_base(symbol: Symbol) -> type:
    """An explicit call through super() qualifies the base, suppressing virtual redispatch."""
    session = symbol._session
    if symbol.cpp_name in session._bases:
        return session._bases[symbol.cpp_name]
    _, entry = session._names[symbol._key]
    if entry.final or entry.kind not in {"struct_decl", "class_decl", "class_template"}:
        raise TypeError(f"{symbol.cpp_name} cannot be used as a C++ base class.")
    virtuals = _virtuals(symbol)

    def initialise(obj: Object, *args: Any) -> None:
        names: set[str] = set()
        for cls in type(obj).__mro__:
            if cls is base:
                break
            names.update(vars(cls))
        overrides = [d for d in virtuals if d.name.rpartition("::")[2] in names]
        missing = [d.name for d in virtuals if d.pure and d not in overrides]
        if missing:
            raise TypeError("Missing pure virtual overrides for " + ", ".join(missing) + ".")
        _construct(symbol, obj, args, overrides)

    members = {"__init__": initialise}
    for d in virtuals:
        if not d.pure and d.access == "public":
            name = d.name.rpartition("::")[2]
            members[name] = _qualified(symbol, name)
    base = type(symbol.cpp_name, (Object,), members)
    session._bases[symbol.cpp_name] = base
    return base
