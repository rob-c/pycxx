"""C++ virtual dispatch to Python through per-instance, strongly retained callback slots."""

from __future__ import annotations

import ctypes as ct
import hashlib
import re
import weakref
from typing import Any

from .arguments import Argument, argument
from .bridge import Reply, boundary
from .containers import _CONTAINER, _pack, _Value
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


#: Standard library inline namespaces vary between libc++ and libstdc++.
_STRING = re.compile(r"std::(?:__\w+::)?(?:string$|basic_string<char[>,])")


def _collection(name: str) -> bool:
    return bool(_CONTAINER.match(name) or _STRING.match(name))


def _parameter(spelling: str, symbol: Symbol) -> Any:
    base = spelling.removeprefix("const ").removesuffix("&").strip()
    if base in _SCALARS:
        return ct.POINTER(_SCALARS[base]) if spelling.endswith("&") else _SCALARS[base]
    if _collection(base):
        if spelling.endswith("&") and not spelling.startswith("const "):
            raise TypeError(f"Mutable STL reference {spelling} requires a native override.")
        return ct.POINTER(Reply)
    entry = symbol._session._names.get(base.partition("<")[0])
    if entry and entry[1].kind in ("struct_decl", "class_decl", "class_template"):
        return ct.POINTER(Reply)
    raise TypeError(f"Unsupported virtual callback type {spelling}.")


def _callback(instance: Object, method: Declaration, symbol: Symbol) -> Argument:
    name = method.name.rpartition("::")[2]
    if method.final or "noexcept" in method.spelling:
        raise TypeError(f"Cannot override final or noexcept C++ method {method.name} in Python.")
    params = [_parameter(t, symbol) for t in method.parameters]
    result = method.result
    if result in _SCALARS:
        params.append(ct.POINTER(_SCALARS[result]))
    elif _collection(result) and result.endswith((">", "string")):
        params.append(ct.POINTER(ct.POINTER(_Value)))
    elif result != "void":
        raise TypeError(f"Unsupported virtual callback type {result} in {method.name}.")

    target = weakref.ref(instance)
    session = symbol._session
    pending = session._pending
    dictionary = session._names[symbol._key][0]

    def call(*args: Any) -> int:
        if getattr(pending, "storage", None) is None:
            # Foreign native threads have no enclosing call to retain callback results.
            return 0
        borrowed: list[Object] = []
        updates: list[tuple[Any, Any]] = []
        try:
            obj = target()
            if obj is None:
                raise ReferenceError("The Python override has expired.")
            inputs: list[Any] = []
            for t, arg in zip(method.parameters, args, strict=False):
                if isinstance(arg, ct.POINTER(Reply)):
                    data = Reply.from_buffer_copy(arg.contents)
                    arg.contents.release = type(data.release)()
                    val = session._result(dictionary, data, None, ())
                    if data.kind == b"r":
                        borrowed.append(val)
                    inputs.append(val)
                elif t.startswith("const ") and t.endswith("&"):
                    inputs.append(arg.contents.value)
                elif t.endswith("&"):
                    copy = type(arg.contents)(arg.contents.value)
                    inputs.append(copy)
                    updates.append((arg, copy))
                else:
                    inputs.append(arg)
            value = getattr(obj, name)(*inputs)
            if result in _SCALARS:
                args[-1][0] = value
            elif result != "void":
                # convert<T> consumes this tree immediately on return to C++.
                pending.storage = _pack(value)
                args[-1][0] = ct.pointer(pending.storage)
            for dest, copy in updates:
                dest[0] = copy
            return 1
        except BaseException as error:
            pending.error = error
            return 0
        finally:
            for ref in borrowed:
                ref._address = 0

    callback = ct.CFUNCTYPE(ct.c_int, *params)(call)
    return Argument("", ct.cast(callback, ct.c_void_p).value, callback)


def _override(index: int, method: Declaration) -> str:
    name = method.name.rpartition("::")[2]
    types: list[str] = []
    args: list[str] = []
    locals_: list[str] = []
    for i, t in enumerate(method.parameters):
        if t in _SCALARS:
            types.append(t)
            args.append(f"a{i}")
        elif t.removeprefix("const ").removesuffix("&").strip() in _SCALARS:
            types.append(t.removesuffix("&") + "*")
            args.append(f"std::addressof(a{i})")
        else:
            locals_.append(f"pycxx_bridge::CallbackInput in{i}(a{i});")
            types.append("pycxx_bridge::Reply*")
            args.append(f"&in{i}.data")
    params = ", ".join(f"{t} a{i}" for i, t in enumerate(method.parameters))
    cv = " const" if method.constant else ""
    done = ""
    if method.result != "void":
        collection = _collection(method.result)
        target = "const pycxx_bridge::Value*" if collection else method.result
        types.append(target + "*")
        args.append("&value")
        locals_.append(target + " value{};")
        done = (
            f"return pycxx_bridge::convert<{method.result}>(*value);"
            if collection
            else "return value;"
        )
    return f"""
        using Callback{index} = int (*)({", ".join(types)});
        Callback{index} cb{index} = nullptr;
        {method.result} {name}({params}){cv} override {{
            {" ".join(locals_)}
            if (!cb{index} || !cb{index}({", ".join(args)}))
                throw std::runtime_error("Python virtual method {name} failed.");
            {done}
        }}
    """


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
    body = "".join(_override(i, d) for i, d in enumerate(methods))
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
