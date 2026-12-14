"""C++ virtual dispatch to Python through per-instance, strongly retained callback slots."""

from __future__ import annotations

import hashlib
import weakref
from typing import Any

from .arguments import Argument, argument
from .bridge import boundary
from .callbacks import Context, callback, override
from .dictionary import Declaration
from .session import Object, Symbol, _params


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
    target = weakref.ref(instance)

    def invoke(*args: Any) -> Any:
        obj = target()
        if obj is None:
            raise ReferenceError("The Python override has expired.")
        return getattr(obj, name)(*args)

    context = Context(symbol._session, symbol._session._names[symbol._key][0])
    return callback(invoke, method, context)


def _constructor(name: str, bases: list[Symbol], groups: tuple[int, ...]) -> str:
    """A tuple per base gives independent initialisers with C++ perfect forwarding."""
    if not groups:
        return f"using Base = {bases[0].cpp_name};\n        using Base::Base;"
    count = sum(groups)
    types = ", ".join(f"class T{i}" for i in range(count))
    params = ", ".join(f"T{i}&& v{i}" for i in range(count))
    start = 0
    init = []
    for symbol, size in zip(bases, groups, strict=True):
        values = ", ".join(f"std::forward<T{i}>(v{i})" for i in range(start, start + size))
        init.append(f"{symbol.cpp_name}({values})")
        start += size
    template = f"template<{types}> " if count else ""
    return template + name + "(" + params + ") : " + ", ".join(init) + " {}"


def _construct(
    bases: list[Symbol], obj: Object, args: tuple[Any, ...], methods: list[Declaration]
) -> None:
    symbol = bases[0]
    session = symbol._session
    dictionary, _ = session._names[symbol._key]
    if any(b._session is not session or session._names[b._key][0] != dictionary for b in bases):
        raise TypeError("Declare all native bases in the same session and dictionary.")
    groups = (
        tuple(len(a) for a in args)
        if (len(bases) > 1 and len(args) == len(bases) and all(isinstance(a, tuple) for a in args))
        else ()
    )
    if groups:
        args = tuple(v for group in args for v in group)
    values = tuple(argument(v, i) for i, v in enumerate(args))
    if any(getattr(v, "_session", session) is not session for v in args):
        raise TypeError("Constructor arguments cannot cross native sessions.")
    callbacks = tuple(_callback(obj, d, symbol) for d in methods)
    body = "".join(override(i, d) for i, d in enumerate(methods))
    parents = ", ".join(b.cpp_name for b in bases)
    digest = repr((parents, body, groups)) if len(bases) > 1 else symbol.cpp_name + body
    ident = hashlib.sha256(digest.encode()).hexdigest()[:20]
    name = "PyCXXDerived_" + ident
    prefix = f"""
    #ifndef {name}_defined
    #define {name}_defined
    struct {name} final : {parents} {{
        {_constructor(name, bases, groups)}
        {body}
    }};
    #endif
    """
    params = ", ".join(v.expression for v in values)
    init = f"auto value = std::make_unique<{name}>({params});\n"
    for i in range(len(methods)):
        start = f"value->cb{i} = reinterpret_cast<{name}::Callback{i}>"
        init += f"{start}(args[{i + len(values)}]);\n"
    if len(bases) > 1:
        session._derived[name] = (prefix, tuple(b._key for b in bases), dictionary)
        init += "pycxx_bridge::owned(*result, value.release());"
    else:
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
        bases = [
            vars(cls)["_native_base"] for cls in type(obj).__mro__ if "_native_base" in vars(cls)
        ]
        methods = {}
        for parent in bases:
            for d in _virtuals(parent):
                key = (d.name.rpartition("::")[2], d.parameters, d.constant)
                methods[key] = d
        overrides = [d for key, d in methods.items() if key[0] in names]
        missing = [d.name for d in methods.values() if d.pure and d not in overrides]
        if missing:
            raise TypeError("Missing pure virtual overrides for " + ", ".join(missing) + ".")
        _construct(bases, obj, args, overrides)

    members: dict[str, Any] = {"__init__": initialise, "_native_base": symbol}
    for d in virtuals:
        if not d.pure and d.access == "public":
            name = d.name.rpartition("::")[2]
            members[name] = _qualified(symbol, name)
    base = type(symbol.cpp_name, (Object,), members)
    session._bases[symbol.cpp_name] = base
    return base
