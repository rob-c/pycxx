"""The sine and the cosine of one angle, taken together as a C++ compiler takes them.

Where a program wants ``sin(x)`` and ``cos(x)`` of the same ``x``, LLVM makes one call of the
two: ``sincos`` with glibc, whose answers are ``sin``'s and ``cos``'s own, and on Apple's
systems ``__sincos_stret``, whose are not quite. Its sine is ``sin``'s in all but a few
thousandths of the angles between -7 and 7 - more of the small ones - and one unit in the last
place away in the rest; its cosine is ``cos``'s. So a compiled ``pt * cos(phi), pt * sin(phi)``
has a sine that no call of ``sin`` gives, and this is where it comes from.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable

__all__ = ["paired_sine", "sincos"]


class _Pair(ctypes.Structure):
    """``struct __double2``: what ``__sincos_stret`` returns in two registers."""

    _fields_ = [("sine", ctypes.c_double), ("cosine", ctypes.c_double)]


def paired_sine(library: object) -> Callable[[float], float]:
    """The sine of ``library``'s combined function where it has one, and ``sin``, which is what
    the compiler's pair is made of everywhere else, where it has not."""
    together = getattr(library, "__sincos_stret", None)
    if together is None:
        return math.sin
    together.restype, together.argtypes = _Pair, [ctypes.c_double]
    return lambda x: float(together(x).sine)


_sine = paired_sine(ctypes.CDLL(None))


def sincos(x: float) -> tuple[float, float]:
    """``sin(x)`` and ``cos(x)`` as compiled code that takes both has them."""
    return _sine(x), math.cos(x)
