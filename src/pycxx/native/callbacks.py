"""Shared C++ and Python calling conventions for virtual functions and std::function."""

from __future__ import annotations

import ctypes as ct
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .arguments import Argument
from .bridge import Reply
from .containers import _CONTAINER, _OPTIONAL, _STRING, _pack, _Value
from .dictionary import Declaration, Dictionary
from .session import Object, Pointer, Session


@dataclass(frozen=True)
class Context:
    """Incoming references use the dictionary of the active call."""

    session: Session
    dictionary: Dictionary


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


def _collection(name: str) -> bool:
    return bool(_CONTAINER.match(name) or _STRING.match(name) or _OPTIONAL.match(name))


@dataclass
class StringRef:
    """Python strings are immutable, so a mutable string reference needs a value slot."""

    value: str


def _base(spelling: str) -> str:
    return spelling.removeprefix("const ").rstrip(" &*")


def _mutable(spelling: str) -> bool:
    return (
        spelling.endswith("&")
        and not spelling.startswith("const ")
        and _collection(_base(spelling))
    )


def _record(spelling: str, context: Context) -> bool:
    entry = context.session._names.get(_base(spelling).partition("<")[0])
    return entry is not None and entry[1].kind in ("struct_decl", "class_decl", "class_template")


def _parameter(spelling: str, context: Context) -> Any:
    base = _base(spelling)
    if spelling.endswith(("&&", "*&")) or spelling.count("*") > 1:
        raise TypeError(f"Unsupported virtual callback type {spelling}.")
    if base in _SCALARS:
        return ct.POINTER(_SCALARS[base]) if spelling.endswith(("&", "*")) else _SCALARS[base]
    if _mutable(spelling) and _OPTIONAL.match(base):
        raise TypeError("Return an optional value instead of passing it by mutable reference.")
    if (_collection(base) and not spelling.endswith("*")) or _record(spelling, context):
        return ct.POINTER(Reply)
    raise TypeError(f"Unsupported virtual callback type {spelling}.")


def _return_pointer(value: Any, spelling: str, context: Context) -> int | None:
    """Only an object of the right type and session can supply a return address."""
    if value is None and spelling.endswith("*"):
        return None
    if isinstance(value, Pointer):
        if not value and spelling.endswith("*") and _base(value.cpp_type) == _base(spelling):
            return None
        value = value.contents
    session = context.session
    if not isinstance(value, Object) or value._session is not session:
        raise TypeError(f"Expected a native {spelling} from this session.")
    if (
        value.cpp_type.startswith("const ")
        and not spelling.startswith("const ")
        and spelling.endswith(("*", "&"))
    ):
        raise TypeError("A virtual override cannot remove const from its return value.")
    session._pending.storage.append(value)
    if _base(value.cpp_type) == _base(spelling):
        return value.address
    if _base(spelling) not in session._hierarchy(_base(value.cpp_type)):
        raise TypeError(f"Cannot return {value.cpp_type} as {spelling}.")
    # Let C++ adjust a derived pointer, including for non-leading bases.
    base = spelling.rstrip(" *&")
    target = f"static_cast<{base}*>(std::addressof({{0}}))"
    address: int = session._call(value._dictionary, target, (value,)).address
    return address


def _read_reply(arg: Any, spelling: str, context: Context, borrowed: list[Object]) -> Any:
    data = Reply.from_buffer_copy(arg.contents)
    arg.contents.release = type(data.release)()
    session = context.session
    dictionary = context.dictionary
    if data.kind in (b"p", b"r"):
        if not data.address:
            return None
        ref = Object(session, dictionary, data, ())
        borrowed.append(ref)
        return ref
    val = session._result(dictionary, data, None, ())
    if _mutable(spelling):
        if isinstance(val, str):
            return StringRef(val)
        if isinstance(val, tuple):
            return list(val)
    return val


def callback(function: Callable[..., Any], method: Declaration, context: Context) -> Argument:
    params = [_parameter(t, context) for t in method.parameters]
    outputs = [i for i, t in enumerate(method.parameters) if _mutable(t)]
    tree = ct.POINTER(ct.POINTER(_Value))
    params.extend(tree for _ in outputs)
    result = method.result
    if result in _SCALARS:
        params.append(ct.POINTER(_SCALARS[result]))
    elif _collection(result) and result.endswith((">", "string")):
        params.append(tree)
    elif _record(result, context) and not result.endswith(("&&", "*&")) and result.count("*") <= 1:
        params.append(ct.POINTER(ct.c_void_p))
    elif result != "void":
        raise TypeError(f"Unsupported virtual callback type {result} in {method.name}.")

    pending = context.session._pending

    def store(slot: Any, value: Any) -> None:
        packed = _pack(value.value if isinstance(value, StringRef) else value)
        pending.storage.append(packed)
        slot[0] = ct.pointer(packed)

    def call(*args: Any) -> int:
        if getattr(pending, "storage", None) is None:
            return 0
        borrowed: list[Object] = []
        updates: dict[int, tuple[Any, Any]] = {}
        try:
            inputs: list[Any] = []
            for t, arg in zip(method.parameters, args, strict=False):
                if isinstance(arg, ct.POINTER(Reply)):
                    inputs.append(_read_reply(arg, t, context, borrowed))
                elif not t.endswith(("&", "*")):
                    inputs.append(arg)
                elif not arg:
                    inputs.append(None)
                elif t.startswith("const "):
                    inputs.append(arg.contents.value)
                else:
                    address = ct.addressof(arg.contents)
                    if address not in updates:
                        updates[address] = (arg, type(arg.contents)(arg.contents.value))
                    inputs.append(updates[address][1])
            value = function(*inputs)
            if result in _SCALARS:
                args[-1][0] = value
            elif _collection(result):
                store(args[-1], value)
            elif result != "void":
                args[-1][0] = _return_pointer(value, result, context)
            for slot, i in enumerate(outputs, start=len(inputs)):
                store(args[slot], inputs[i])
            for dest, copy in updates.values():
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


def _returned(result: str) -> tuple[str, str]:
    if result in _SCALARS:
        return result, "return value;"
    if _collection(result):
        return "const pycxx_bridge::Value*", f"return pycxx_bridge::convert<{result}>(*value);"
    base = result.rstrip(" &*")
    deref = "" if result.endswith("*") else "*"
    target = "const void*" if base.startswith("const ") else "void*"
    return target, f"return {deref}static_cast<{base}*>(value);"


def _body(index: int, method: Declaration) -> tuple[str, str, str]:
    name = method.name.rpartition("::")[2]
    types: list[str] = []
    args: list[str] = []
    locals_: list[str] = []
    for i, t in enumerate(method.parameters):
        if _base(t) in _SCALARS:
            types.append(t.removesuffix("&") + "*" if t.endswith("&") else t)
            args.append(f"std::addressof(a{i})" if t.endswith("&") else f"a{i}")
        else:
            locals_.append(f"pycxx_bridge::CallbackInput in{i}(a{i});")
            types.append("pycxx_bridge::Reply*")
            args.append(f"&in{i}.data")
    params = ", ".join(f"{t} a{i}" for i, t in enumerate(method.parameters))
    conversions: list[str] = []
    assignments: list[str] = []
    for i, t in enumerate(method.parameters):
        if _mutable(t):
            types.append("const pycxx_bridge::Value**")
            args.append(f"&out{i}")
            locals_.append(f"const pycxx_bridge::Value *out{i} = nullptr;")
            conversions.append(f"auto changed{i} = pycxx_bridge::convert<{_base(t)}>(*out{i});")
            assignments.append(f"a{i} = std::move(changed{i});")
    done = ""
    if method.result != "void":
        target, done = _returned(method.result)
        types.append(target + "*")
        args.append("&value")
        locals_.append(target + " value{};")
    done = " ".join([*conversions, *assignments, done])
    call = f"""
            {" ".join(locals_)}
            if (!cb{index} || !cb{index}({", ".join(args)}))
                throw std::runtime_error("Python virtual method {name} failed.");
            {done}
        """
    return f"int (*)({', '.join(types)})", params, call


def override(index: int, method: Declaration) -> str:
    name = method.name.rpartition("::")[2]
    cv = " const" if method.constant else ""
    kind, params, call = _body(index, method)
    return f"""
        using Callback{index} = {kind};
        Callback{index} cb{index} = nullptr;
        {method.result} {name}({params}){cv} override {{{call}}}
    """


def _parameters(text: str) -> tuple[str, ...]:
    """Nested STL products contain commas of their own."""
    if not text or text == "void":
        return ()
    parts = []
    depth = start = 0
    for i, character in enumerate(text):
        if character == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
        depth += (character in "<(") - (character in ">)")
    return (*parts, text[start:].strip())


def callable_argument(
    value: Callable[..., Any], index: int, hint: str, session: Session, dictionary: Dictionary
) -> Argument:
    """A retained std::function must never invoke the Python trampoline after its call ends."""
    match = re.fullmatch(r"std::(?:__\w+::)?function<(.+?)\s*\((.*)\)>", _base(hint))
    if not match:
        raise TypeError("Select an overload taking std::function for this Python callable.")
    result, args = match.groups()
    entry = Declaration(
        "callback",
        "function",
        hint,
        "public",
        0,
        result=result.strip(),
        parameters=_parameters(args),
    )
    keep = callback(value, entry, Context(session, dictionary))
    kind, params, body = _body(index, entry)
    setup = f"auto owner{index} = std::make_shared<std::thread::id>(std::this_thread::get_id());"
    capture = f"cb{index}=reinterpret_cast<{kind}>(args[{index}]), weak=std::weak_ptr(owner{index})"
    expression = f"""{_base(hint)}([{capture}]({params}) -> {entry.result} {{
        auto caller = weak.lock();
        if (!caller || *caller != std::this_thread::get_id())
            throw std::runtime_error("A Python callback requires its original active call.");
        {body}
    }})"""
    return Argument(expression, keep.address, keep.keep, setup)
