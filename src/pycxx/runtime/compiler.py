"""The compiler's own builtins: what a C++ program's ``__builtin_...`` calls compute.

A C++ program may ask the compiler directly for a question the hardware answers in one
instruction, and a library does that where the answer is in the middle of a loop - ROOT's
quantiser counts the leading zeroes of a quantised value with ``__builtin_clz`` and its
trailing zeroes with ``__builtin_ctz``. The names are the compiler's rather than the
standard library's, so nothing in :mod:`pycxx.std` has them; Python answers the same
questions with ``int.bit_length``, so they are given here rather than refused.

The widths are the C++ ones: ``__builtin_clz`` counts in an ``unsigned int`` and
``__builtin_clzll`` in an ``unsigned long long``. C leaves both undefined for zero - a
program that asks has already ruled zero out - and Python's answer for it, the whole
width, is what a count of the leading zeroes of zero is.
"""

from __future__ import annotations

from typing import Any

__all__ = ["__builtin_clz", "__builtin_clzll", "__builtin_ctz", "__builtin_ctzll"]


def __builtin_clz(value: Any) -> int:
    """``__builtin_clz(x)``: the zero bits above the top set bit of a 32-bit unsigned."""
    return 32 - int(value & 0xFFFFFFFF).bit_length()


def __builtin_clzll(value: Any) -> int:
    """``__builtin_clzll(x)``: the same count in a 64-bit ``unsigned long long``."""
    return 64 - int(value & 0xFFFFFFFFFFFFFFFF).bit_length()


def __builtin_ctz(value: Any) -> int:
    """``__builtin_ctz(x)``: the zero bits below the bottom set bit - C's is undefined
    for zero, where this answers the width, which no caller of it reads."""
    held = int(value & 0xFFFFFFFF)
    return 32 if not held else (held & -held).bit_length() - 1


def __builtin_ctzll(value: Any) -> int:
    """``__builtin_ctzll(x)``: the same count in a 64-bit ``unsigned long long``."""
    held = int(value & 0xFFFFFFFFFFFFFFFF)
    return 64 if not held else (held & -held).bit_length() - 1
