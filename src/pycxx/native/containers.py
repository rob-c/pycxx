"""A recursive argument tree keeps template instantiations independent of container length."""

from __future__ import annotations

import ctypes as ct
import re
from typing import Any

from .arguments import Argument

#: The compiler expands aliases and may spell the implementation's inline namespace.
_CONTAINER = re.compile(
    r"std::(?:__\w+::)?(?:vector|list|deque|array|tuple|pair|map|unordered_map|set|unordered_set)<"
)
#: Nullable value parameters carry their element type even when the Python argument is None.
_OPTIONAL = re.compile(r"std::(?:__\w+::)?optional<")
#: Preserve embedded zeroes in string values, including libc++ and libstdc++ spellings.
_STRING = re.compile(r"std::(?:__\w+::)?(?:string$|basic_string<char[>,])")


def typed_value(value: Any, hint: str) -> bool:
    target = hint.removeprefix("const ").rstrip(" &")
    if target.endswith("*"):
        return False
    if _OPTIONAL.match(target):
        return True
    return isinstance(value, (bytes, str)) and bool(_STRING.match(target))


class _Value(ct.Structure):
    """Owned recursively by ctypes, including byte strings with embedded zeroes."""


_Value._fields_ = [
    ("kind", ct.c_char),
    ("integer", ct.c_longlong),
    ("natural", ct.c_ulonglong),
    ("real", ct.c_double),
    ("text", ct.c_char_p),
    ("children", ct.POINTER(_Value)),
]


def _pack(value: Any) -> _Value:
    if value is None:
        return _Value(kind=b"v")
    if isinstance(value, (bytes, str)):
        data = value.encode() if isinstance(value, str) else value
        return _Value(kind=b"s", natural=len(data), text=data)
    if isinstance(value, int):
        if 0 <= value < 2**64:
            return _Value(kind=b"u", natural=value)
        if -(2**63) <= value < 0:
            return _Value(kind=b"i", integer=value)
        raise OverflowError("The integer element does not fit a native 64-bit integer.")
    if isinstance(value, float):
        return _Value(kind=b"f", real=value)
    if isinstance(value, dict):
        value = list(value.items())
    if isinstance(value, (list, tuple, range, set, frozenset)):
        children = (_Value * len(value))(*map(_pack, value))
        return _Value(kind=b"l", natural=len(value), children=children)
    raise TypeError(f"Cannot convert a {type(value).__name__} to an STL element.")


def _infer(value: Any) -> str:
    if isinstance(value, tuple):
        return "std::tuple<" + ", ".join(map(_infer, value)) + ">"
    if isinstance(value, (list, range, dict, set, frozenset)):
        if not value:
            raise TypeError("Select a C++ overload before passing an untyped empty container.")
        if isinstance(value, dict):
            keys, mapped = _common(value), _common(value.values())
            return f"std::map<{keys}, {mapped}>"
        kind = "set" if isinstance(value, (set, frozenset)) else "vector"
        return f"std::{kind}<{_common(value)}>"
    scalars = {int: "int", float: "double", str: "std::string", bool: "bool"}
    if type(value) not in scalars:
        raise TypeError("Select a C++ overload for this container's element type.")
    return scalars[type(value)]


def _common(items: Any) -> str:
    types = set(map(_infer, items))
    if len(types) == 1:
        return types.pop()
    if types <= {"int", "double"}:
        return "double"
    raise TypeError("The elements have no common C++ type. Select an overload explicitly.")


def container(value: Any, index: int, hint: str) -> Argument:
    target = hint.removeprefix("const ").rstrip(" &")
    if not _CONTAINER.match(target) and not typed_value(value, hint):
        target = _infer(value)
    storage = _pack(value)
    expr = f"pycxx_bridge::convert<{target}>(*static_cast<pycxx_bridge::Value*>(args[{index}]))"
    return Argument(expr, ct.addressof(storage), storage)
