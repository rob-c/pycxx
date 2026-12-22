"""The platform model a translation is for: the widths of its machine's types.

C++ spells its types one way and sizes them another: a ``long`` is 64 bits on
the LP64 Unix the reference machine runs, 32 on the ILP32 Unixes and on
Windows' LLP64, and an object's size - a pointer's, a container's, a class
with a pointer member's - follows the machine, not the spelling. This module
is the one authority for those numbers: :data:`MODELS` holds a model per
platform family, :func:`activate` makes the engine answer for one, and
:func:`active` says which is in force.

The default is the reference machine - LP64, macOS on ARM64, a signed
``char``, a 32-bit ``wchar_t`` and a ``long double`` the library doubles -
which is what the numbers were before the platform model existed, so the
suite's bit-exact expectations hold: :func:`activate` is the only way the
answers change. A model is a property of the whole process, as a real
cross-compiler's ``-m32`` is: translate-time constants, the emitted code's
runtime tables and the reflection layer all read the same model, switched
together.

The model is chosen by the ``PYCXX_PLATFORM`` environment variable at import
- ``lp64`` (the default), ``llp64``, ``ilp32`` or ``ilp16`` - or by
:func:`activate` before a translation. The C++ standard fixes ``short`` at no
less than 16 bits, ``long long`` at 64, and the fixed-width aliases
(``int32_t``, …) at their widths on every platform; what a model chooses is
``int`` (16 on ILP16, 32 elsewhere), ``long`` (32 on ILP32, LLP64 and ILP16,
64 on LP64), the pointer (the platform's word), and the spellings the
standard's and POSIX's typedefs stand for.

Arithmetic that depends only on a type's *width*, not its identity - the
usual arithmetic conversions, where ``int`` and a same-width ``long`` agree
on every value an operation can give - is left width-driven as it was: the
engine answers with the narrower spelling when two types tie, which changes
no value.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["MODELS", "Model", "active", "activate"]


@dataclass(frozen=True)
class Model:
    """One platform's widths: the numbers every other module asks for by name."""

    #: The model's name, as ``PYCXX_PLATFORM`` and :func:`activate` spell it.
    name: str
    #: The machine word a pointer takes, in bits - 16, 32 or 64.
    pointer_bits: int
    #: ``int``'s width in bits: 32, or 16 on the smallest machines.
    int_bits: int
    #: ``long``'s width in bits: 64 on LP64, 32 on the other models.
    long_bits: int
    #: ``wchar_t``'s width in bits: 32 on the Unixes, 16 on Windows and ILP16.
    wchar_bits: int
    #: Is ``char`` unsigned, as MSVC's and the small machines' is?
    char_unsigned: bool
    #: What ``long double`` is: the reference machine's library doubles it.
    long_double_bits: int = 64
    #: POSIX's <sys/types.h> on this platform: a Unix's sizes, tracking ``long``.
    posix: dict[str, str] | None = None

    def integral(self) -> dict[str, int]:
        """The integral types, canonically spelled, and this platform's width of each.

        The standard fixes what a model does not choose: ``bool`` and the
        ``char``s a byte, ``short`` 16, ``long long`` 64, ``char16_t`` 16 and
        ``char32_t`` 32, whatever else the machine does.
        """
        return {
            "bool": 8,
            "char": 8,
            "signed char": 8,
            "unsigned char": 8,
            "short": 16,
            "unsigned short": 16,
            "int": self.int_bits,
            "unsigned int": self.int_bits,
            "long": self.long_bits,
            "unsigned long": self.long_bits,
            "long long": 64,
            "unsigned long long": 64,
            "wchar_t": self.wchar_bits,
            "char16_t": 16,
            "char32_t": 32,
        }

    def floating(self) -> dict[str, int]:
        """The floating types, and their width in bits on this platform."""
        return {"float": 32, "double": 64, "long double": self.long_double_bits}

    def typedefs(self) -> dict[str, str]:
        """The standard's and POSIX's typedefs, as the types they stand for here.

        A fixed-width alias stands for the first standard type of its width in
        promotion order - ``int32_t`` is ``int`` where ``int`` is 32 and
        ``long`` where only ``long`` is; the pointer-wide aliases (``size_t``,
        ``ptrdiff_t``, ``intptr_t``) stand for a type as wide as the
        platform's pointer, which is ``long`` on the Unixes and the 64-bit
        ``long long`` on LLP64; and POSIX's sizes track ``long`` as the
        Unixes' headers have them. Each standard name is spelled under
        ``std::`` as well. ``std::byte`` is not one of them: it is an
        enumeration of its own, ``enum class byte : unsigned char``, and a
        name that is not the type it holds - a field of it is a byte and not
        an ``unsigned char``, and a library names it ``std::byte``.
        """
        aliases = self.aliases()
        found = dict(aliases)
        found.update({f"std::{name}": spelled for name, spelled in aliases.items()})
        found.update(self.posix or _UNIX_SYS_TYPES)
        return found

    def aliases(self) -> dict[str, str]:
        """The standard's wide and fixed-width aliases, spelled for this platform."""
        word = _word_of(self.int_bits, self.long_bits, 64)
        pointer = _word_of(self.int_bits, self.long_bits, self.pointer_bits)
        return {
            "size_t": "unsigned " + pointer,
            "ssize_t": pointer,
            "ptrdiff_t": pointer,
            "intptr_t": pointer,
            "uintptr_t": "unsigned " + pointer,
            "intmax_t": word,
            "uintmax_t": "unsigned " + word,
            "int8_t": "signed char",
            "uint8_t": "unsigned char",
            "int16_t": "short",
            "uint16_t": "unsigned short",
            "int32_t": _word_of(self.int_bits, self.long_bits, 32),
            "uint32_t": "unsigned " + _word_of(self.int_bits, self.long_bits, 32),
            "int64_t": word,
            "uint64_t": "unsigned " + word,
            "time_t": self.time_t,
            "clock_t": self.clock_t,
        }

    #: What ``time_t`` is on this platform: the Unixes' ``long``, Windows' 64-bit one.
    time_t: str = "long"
    #: What ``clock_t`` is: ``long`` on MSVC and the Unixes both.
    clock_t: str = "long"

    def dtypes(self) -> dict[str, Any]:
        """The NumPy type of each C++ arithmetic type, as this platform has it.

        ``numeric_limits`` of every arithmetic type is known when the program
        is translated, and the numbers come from the width: the platform, not
        the host machine, decides what ``numeric_limits<long>::max()`` is. The
        fixed-width aliases (``int8_t``, …) are the widths they name on every
        platform, and a container's storage is the same table: a
        ``std::vector<long>`` holds 32-bit numbers on an ILP32 platform.
        """
        return {
            "bool": np.bool_,
            "char": np.uint8 if self.char_unsigned else np.int8,
            "signed char": np.int8,
            "unsigned char": np.uint8,
            "wchar_t": getattr(np, f"int{self.wchar_bits}"),
            "char8_t": np.uint8,
            "char16_t": np.uint16,
            "char32_t": np.uint32,
            "short": np.int16,
            "unsigned short": np.uint16,
            "int": getattr(np, f"int{self.int_bits}"),
            "unsigned int": getattr(np, f"uint{self.int_bits}"),
            "unsigned": getattr(np, f"uint{self.int_bits}"),
            "long": getattr(np, f"int{self.long_bits}"),
            "unsigned long": getattr(np, f"uint{self.long_bits}"),
            "long long": np.int64,
            "unsigned long long": np.uint64,
            "int8_t": np.int8,
            "uint8_t": np.uint8,
            "int16_t": np.int16,
            "uint16_t": np.uint16,
            "int32_t": np.int32,
            "uint32_t": np.uint32,
            "int64_t": np.int64,
            "uint64_t": np.uint64,
            "size_t": getattr(np, f"uint{self.pointer_bits}"),
            "ssize_t": getattr(np, f"int{self.pointer_bits}"),
            "ptrdiff_t": getattr(np, f"int{self.pointer_bits}"),
            "intptr_t": getattr(np, f"int{self.pointer_bits}"),
            "uintptr_t": getattr(np, f"uint{self.pointer_bits}"),
            "intmax_t": np.int64,
            "uintmax_t": np.uint64,
            "float": np.float32,
            "double": np.float64,
            "long double": getattr(np, f"float{self.long_double_bits}"),
        }

    def storages(self) -> dict[str, str]:
        """The NumPy storage name of each arithmetic type: a container's elements and a
        ``reinterpret_cast``'s view of bytes are laid out as this platform has them."""
        return {name: np.dtype(kind).name for name, kind in self.dtypes().items()}


def _word_of(int_bits: int, long_bits: int, bits: int) -> str:
    """The first standard type of ``bits`` wide, in promotion order, on that model."""
    if bits < int_bits:
        return "short"
    if bits == int_bits:
        return "int"
    return "long" if bits == long_bits else "long long"


#: POSIX's <sys/types.h>, whose sizes are a Unix's, tracking ``long``.
_UNIX_SYS_TYPES: dict[str, str] = {
    "pid_t": "int",
    "uid_t": "unsigned int",
    "gid_t": "unsigned int",
    "mode_t": "unsigned int",
    "off_t": "long",
    "dev_t": "unsigned long",
    "ino_t": "unsigned long",
    "nlink_t": "unsigned long",
}


#: The four platforms the engine models. LP64 is the reference machine the numbers were
#: before this module existed; the others are the families the standard and the platforms'
#: headers spell the same types differently on.
MODELS: dict[str, Model] = {
    "lp64": Model("lp64", pointer_bits=64, int_bits=32, long_bits=64, wchar_bits=32,
                  char_unsigned=False),
    "llp64": Model("llp64", pointer_bits=64, int_bits=32, long_bits=32, wchar_bits=16,
                   char_unsigned=True, time_t="long long"),
    "ilp32": Model("ilp32", pointer_bits=32, int_bits=32, long_bits=32, wchar_bits=32,
                   char_unsigned=False),
    "ilp16": Model("ilp16", pointer_bits=16, int_bits=16, long_bits=32, wchar_bits=16,
                   char_unsigned=True),
}

#: The model in force, switched by :func:`activate`.
_ACTIVE: list[Model] = [MODELS["lp64"]]


def active() -> Model:
    """The platform the engine answers for, as :func:`activate` last set it."""
    return _ACTIVE[0]


def activate(name: str) -> None:
    """Answer for the platform ``name`` from here on: the whole engine's numbers -
    widths, ``sizeof``, the standard's and POSIX's typedef spellings, the numeric
    limits, the pointer-sized objects - become that platform's, together.

    The tables the engine imported are kept and rewritten in place, so every
    module that read them answers for the new platform without being reloaded,
    as a compiler's ``-m32`` switch does. The suite's reference platform, LP64,
    is what is in force until this is called - or until ``PYCXX_PLATFORM``
    names another at import, which is the same choice made by the environment.
    """
    model = MODELS[name]
    from . import ctype as ctype
    from . import dialect as dialect
    from . import infer as infer
    from . import sizes as sizes
    from .std import stdlib as stdlib

    _swap(ctype.INTEGRAL, model.integral())
    _swap(ctype.FLOATING, model.floating())
    _swap(ctype.SIZES, {n: bits // 8 for n, bits in
                        {**model.integral(), **model.floating()}.items()})
    _swap(ctype.STD_TYPEDEFS, model.typedefs())
    _swap(stdlib._KINDS, model.dtypes())
    _swap(stdlib._TYPEDEFS, model.typedefs())
    _ACTIVE[0] = model
    # The runtime's objects follow too: a container's storage width, and the string sizes'
    # arithmetic on this platform's size_t, are read after the switch as before it.
    from .std import containers as containers
    from .std import strings as strings

    _swap(containers.NUMBERS, model.storages())
    strings._SIZE_T = 2**model.pointer_bits
    strings.npos = strings._SizeType(2**model.pointer_bits - 1)
    stdlib._npos = strings.npos
    # The runtime a translated program star-imports bound the same names when the process
    # started; rebind them too, so one run after a switch sees this platform's, as a program
    # compiled for a platform does.
    from . import runtime as runtime
    from .runtime import strings as runtime_strings

    runtime_strings.npos = strings.npos
    runtime.npos = strings.npos
    # The dialect in force has the merged spelling table cached from the platform it was
    # last asked in; drop it, so the next translation resolves aliases to this platform's.
    dialect.active().__dict__.pop("all_typedefs", None)
    sizes.rebuild()


def _swap(table: dict, replacement: dict) -> None:
    """Rewrite ``table``'s entries to ``replacement``'s, keeping the object identity every
    importer bound."""
    table.clear()
    table.update(replacement)


#: The platform a process asked for by environment before the engine was imported:
#: switched on once every module has been, by ``pycxx`` itself.
_PENDING: list[str] = []

if given := os.environ.get("PYCXX_PLATFORM"):
    if given not in MODELS:
        raise SystemExit(
            f"PYCXX_PLATFORM names {given!r}, which is no platform this engine models "
            f"(one of: {', '.join(MODELS)})."
        )
    _PENDING.append(given)
