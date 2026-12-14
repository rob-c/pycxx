"""Typed argument storage is retained for any borrowed pointer a call returns."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from typing import Any

import numpy as np

#: ctypes can alias C types of identical representation on a given platform.
_TYPES = {
    ct.c_bool: "bool",
    ct.c_byte: "signed char",
    ct.c_ubyte: "unsigned char",
    ct.c_char: "char",
    ct.c_short: "short",
    ct.c_ushort: "unsigned short",
    ct.c_int: "int",
    ct.c_uint: "unsigned int",
    ct.c_longlong: "long long",
    ct.c_ulonglong: "unsigned long long",
    ct.c_long: "long",
    ct.c_ulong: "unsigned long",
    ct.c_float: "float",
    ct.c_double: "double",
}


@dataclass(frozen=True)
class Argument:
    """The C++ expression determines the cache key, independent of the argument's value."""

    expression: str
    address: int | None
    keep: Any
    setup: str = ""


def _number(value: int) -> Any:
    if -(2**31) <= value < 2**31:
        return ct.c_int(value)
    if -(2**63) <= value < 2**63:
        return ct.c_longlong(value)
    if 0 <= value < 2**64:
        return ct.c_ulonglong(value)
    raise OverflowError("The Python integer does not fit a native 64-bit integer.")


def argument(value: Any, index: int) -> Argument:
    from .session import Object, Pointer

    slot = f"args[{index}]"
    if isinstance(value, Object):
        return Argument(f"(*static_cast<{value.cpp_type}*>({slot}))", value.address, value)
    if isinstance(value, Pointer):
        return Argument(f"static_cast<{value.cpp_type}*>({slot})", value.address, value)
    if value is None:
        return Argument("nullptr", None, None)
    if isinstance(value, (bytes, str)):
        data = ct.create_string_buffer(value.encode() if isinstance(value, str) else value)
        return Argument(f"static_cast<const char*>({slot})", ct.addressof(data), data)
    if isinstance(value, np.ndarray):
        if not (
            value.dtype.isnative
            and value.flags.c_contiguous
            and value.flags.aligned
            and value.flags.writeable
            and value.dtype.kind in "biuf"
        ):
            raise TypeError("Pass an aligned, writable, contiguous native numeric array.")
        data_type = np.ctypeslib.as_ctypes_type(value.dtype)
        if data_type in _TYPES:
            kind = _TYPES[data_type]
            return Argument(f"static_cast<{kind}*>({slot})", value.ctypes.data, value)
    if isinstance(value, (ct.Array, ct._Pointer)):
        element = _TYPES.get(value._type_)
        if element is not None:
            return Argument(
                f"static_cast<{element}*>({slot})", ct.cast(value, ct.c_void_p).value, value
            )
    return _scalar(value, slot)


def _scalar(value: Any, slot: str) -> Argument:
    if type(value) in _TYPES:
        kind = _TYPES[type(value)]
        return Argument(f"(*static_cast<{kind}*>({slot}))", ct.addressof(value), value)
    data: Any
    if isinstance(value, bool):
        data, kind = ct.c_bool(value), "bool"
    elif isinstance(value, int):
        data = _number(value)
        kind = "long long" if type(data) is ct.c_longlong else _TYPES[type(data)]
    elif isinstance(value, float):
        data, kind = ct.c_double(value), "double"
    else:
        raise TypeError(f"No native C++ conversion is registered for {type(value).__name__}.")
    # Python literals are prvalues, whereas typed ctypes storage is a mutable lvalue.
    return Argument(f"static_cast<{kind}>(*static_cast<{kind}*>({slot}))", ct.addressof(data), data)
