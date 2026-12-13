"""Floating-point contraction: ``a * b + c`` rounded once where a C++ compiler fuses it.

Clang's default, ``-ffp-contract=on``, lets it turn a multiply and an add written in one
expression into one fused multiply-add, which rounds once where the two operations round
twice. Whether it does depends on the processor: on arm64 the instruction is always there
and clang always uses it, so every ``x * y + z`` in ROOT's libraries, and in a macro cling
compiles, is fused; on x86-64 the baseline ROOT is built for has no fused multiply-add and
nothing is. A number made by a multiply-add is therefore ROOT's to the last bit only when
it is rounded as the machine it runs on would round it, and :data:`CONTRACTS` is that one
decision, made once from the machine.

The rule clang follows is narrow, and the callers follow it too: only a product that is
itself an operand of the ``+`` or ``-`` is fused - not one stored in a variable first, not
one converted to another type on the way, and not one of two constants, which the compiler
works out before any instruction is chosen. ``a * b - c`` is ``fma(a, b, -c)`` and
``c - a * b`` is ``fma(-a, b, c)``; ``x += a * b`` is ``fma(a, b, x)``.

:func:`fma` is the fused operation itself, correctly rounded: Python's own from 3.13, the C
library's before that, and for arrays an exact algorithm on NumPy's arithmetic.
:func:`fmuladd` is LLVM's intrinsic of that name - fused where :data:`CONTRACTS` says the
compiler fuses, the plain product and sum where it does not - and :func:`fmuladdf` is its
``float`` form.
"""

from __future__ import annotations

import importlib as _importlib
import math
import platform
import sys as _sys
from collections.abc import Callable
from fractions import Fraction
from typing import Any, overload

import numpy as np

from .arith import f32

__all__ = [
    "CONTRACTS", "accumulate", "accumulate_at", "contracts", "fma", "fmaf", "fmuladd", "fmuladdf",
]  # fmt: skip

#: The processors whose compilers fuse a multiply and an add written together: the arm64
#: Macs and Linux machines ROOT runs on, under each one's name for the architecture.
FUSING = ("arm64", "aarch64")


def contracts(machine: str) -> bool:
    """Whether clang contracts ``a * b + c`` on ``machine``, as ``platform.machine()`` names it."""
    return machine.lower() in FUSING


#: Whether this machine's compiled C++ - ROOT's libraries and cling's macros - fuses its
#: multiply-adds. Every fused site in xrdroot reads this one flag.
CONTRACTS = contracts(platform.machine())


def _exact_fma(a: float, b: float, c: float) -> float:
    """``a * b + c`` worked out exactly in rationals and rounded once - slow, and always right,
    for a C library without ``fma`` and for the arguments the array algorithm cannot take."""
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return a * b + c
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    if exact == 0:
        # A zero sum is signed as the rounded operations would sign it: -0 only from two -0s.
        return a * b + c
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


def _c_fma() -> Callable[[float, float, float], float]:
    """The C library's ``fma``, where Python's ``math`` has none: correctly rounded, and the
    exact function the oracle's compiler emits; the rational one where there is no C library."""
    import ctypes
    import ctypes.util

    try:
        found = ctypes.CDLL(ctypes.util.find_library("m") or None).fma
    except (OSError, AttributeError):
        return _exact_fma
    found.restype = ctypes.c_double
    found.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    return found


def _quiet(fused: Callable[[float, float, float], float]) -> Callable[[float, float, float], float]:
    """Python's own ``fma``, answering as C's does where it raises instead: not a number for an
    infinity times nothing, and an infinity, of the product's sign, for what is too large."""

    def quiet(a: float, b: float, c: float) -> float:
        try:
            return fused(a, b, c)
        except ValueError:
            return math.nan
        except OverflowError:
            return math.copysign(math.inf, a) * math.copysign(1.0, b)

    return quiet


#: Python's own ``fma``, which it has from 3.13.
_own: Callable[[float, float, float], float] | None = getattr(math, "fma", None)
#: The scalar fused multiply-add, from wherever this Python finds one.
_scalar: Callable[[float, float, float], float] = _quiet(_own) if _own else _c_fma()

#: Dekker's splitter, ``2**27 + 1``: a double times it splits into two halves of 26 bits.
_SPLIT = 134217729.0
#: The largest magnitude a factor may have for the split not to overflow, and for the product
#: and the sum not to: far above any number a multiply-add is used on here.
_HUGE = 2.0**995
#: How many steps of a sum :func:`accumulate` first tries at once, and the fewest it tries.
_WINDOW = 64
#: How many candidate steps of a window are fused one at a time before the rest are fused as an
#: array: the first candidate usually parts, and calling into the array algorithm for it costs
#: more than a handful of scalar steps.
_WALK = 8
#: The smallest magnitude a product or a result may have for every step to stay exact: below
#: it the product's rounding error, or the result, would be subnormal.
_TINY = 2.0**-960
#: The most a rounded product can lose, relative to itself: half an ulp of it.
_PRODUCT_ERROR = 2.0**-53
#: What a product whose own rounding went subnormal can lose instead: the least subnormal.
_SUBNORMAL = 2.0**-1074
#: A hair under one: a part in ``2**53``, which moves a power of two into the binade below it and
#: leaves every other sum where it was.
_NEAR = 1.0 - 2.0**-53
#: The exponent field of a double: its sign and its significand taken away.
_EXPONENT = 0x7FF0000000000000
#: 53 in the exponent field: taken off a double's exponent field it leaves ``2**(e-53)`` - half
#: the gap from the sum to its larger neighbour.
_HALF_GAP = 53 << 52
#: The bound on a product's error above which a fused step may overflow where its plain sum did
#: not: a candidate, since nothing in the two-sum holds near the top of the exponent range.
_HUGE_ERROR = _HUGE * _PRODUCT_ERROR


def _two_product(a: Any, b: Any) -> tuple[Any, Any]:
    """The product rounded, and what the rounding lost - exactly, by Dekker's splitting."""
    p = a * b
    t = _SPLIT * a
    ah = t - (t - a)
    al = a - ah
    t = _SPLIT * b
    bh = t - (t - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    """The sum rounded, and what the rounding lost - exactly, by Knuth's six operations."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _odd_sum(a: Any, b: Any) -> Any:
    """``a + b`` rounded to odd: an inexact sum that lands on an even last bit is moved to its
    odd neighbour on the side of the exact value, so no later rounding can tie."""
    s, lost = _two_sum(a, b)
    even = (s.view(np.int64) & 1) == 0
    toward = np.where(lost > 0, np.inf, -np.inf)
    return np.where((lost != 0) & even, np.nextafter(s, toward), s)


def _array_fma(a: Any, b: Any, c: Any) -> Any:
    """Boldo and Melquiond's emulated fused multiply-add on whole arrays: the exact product,
    its exact sum with ``c``, the two small parts added with rounding to odd, and one rounding
    to nearest at the end - which is the correctly rounded ``a * b + c`` wherever nothing
    overflows or goes subnormal. Elements outside that are worked out one at a time."""
    with np.errstate(all="ignore"):
        uh, ul = _two_product(a, b)
        th, tl = _two_sum(c, uh)
        z = th + _odd_sum(tl, ul)
        sizes = np.maximum(np.abs(a), np.abs(b))
        safe = (sizes < _HUGE) & (np.abs(c) < _HUGE) & np.isfinite(c)
        safe &= ((np.abs(uh) >= _TINY) | (uh == 0) & ((a == 0) | (b == 0))) & (np.abs(z) >= _TINY)
    if safe.all():
        return z
    for at in zip(*np.nonzero(~safe), strict=True):
        z[at] = _scalar(float(a[at]), float(b[at]), float(c[at]))
    return z


@overload
def fma(a: float, b: float, c: float) -> float: ...
@overload
def fma(a: Any, b: Any, c: Any) -> Any: ...
def fma(a: Any, b: Any, c: Any) -> Any:
    """``std::fma``: ``a * b + c`` rounded once - of numbers, or of arrays element by element."""
    if np.ndim(a) or np.ndim(b) or np.ndim(c):
        arrays = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in (a, b, c)))
        return _array_fma(*(np.array(x) for x in arrays))
    return _scalar(float(a), float(b), float(c))


@overload
def fmaf(a: float, b: float, c: float) -> float: ...
@overload
def fmaf(a: Any, b: Any, c: Any) -> Any: ...
def fmaf(a: Any, b: Any, c: Any) -> Any:
    """``std::fmaf``: ``a * b + c`` of three floats, rounded once to a float - of numbers, or of
    arrays element by element, as a fill loop written as arrays computes it.

    The product of two floats is exact in a double, so the double sum's one rounding is the
    only error before the float's; rounding twice is wrong only when the double lands on the
    midpoint of two floats, where what the double sum lost says which way the exact one lies.
    """
    if np.ndim(a) or np.ndim(b) or np.ndim(c):
        return _array_fmaf(*np.broadcast_arrays(*(np.asarray(x, np.float64) for x in (a, b, c))))
    product = a * b
    total = product + c
    nearest = np.float32(total)
    if float(nearest) == total:
        return total
    back = total - product
    lost = (product - (total - back)) + (c - back)
    other = np.nextafter(nearest, np.float32(math.copysign(np.inf, total - float(nearest))))
    if lost == 0 or (float(nearest) + float(other)) / 2 != total:
        return float(nearest)
    return float(max(nearest, other) if lost > 0 else min(nearest, other))


def _array_fmaf(a: Any, b: Any, c: Any) -> Any:
    """:func:`fmaf` of whole arrays: each double sum rounded to the float on the side of
    what it lost, wherever it lies exactly between two floats."""
    with np.errstate(all="ignore"):
        total, lost = _two_sum(a * b, c)
        nearest = total.astype(np.float32)
        toward = np.where(total > nearest, np.float32(np.inf), np.float32(-np.inf))
        other = np.nextafter(nearest, toward)
        tie = (nearest.astype(np.float64) + other.astype(np.float64)) / 2 == total
        beyond = np.where(lost > 0, np.maximum(nearest, other), np.minimum(nearest, other))
        return np.where(tie & (lost != 0), beyond, nearest).astype(np.float64)


def _numeric(value: Any) -> bool:
    """Is ``value`` a number, or an array of numbers - something a fused multiply-add takes?"""
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "biuf"
    return isinstance(value, (int, float, np.number))


@overload
def fmuladd(a: float, b: float, c: float) -> float: ...
@overload
def fmuladd(a: Any, b: Any, c: Any) -> Any: ...
def fmuladd(a: Any, b: Any, c: Any) -> Any:
    """``a * b + c`` as compiled C++ computes it on this machine: fused where it
    :data:`CONTRACTS`, the product and the sum each rounded where it does not.

    Numbers and arrays of numbers are fused; anything else - an object with arithmetic of
    its own - is multiplied and added as it defines those, which is all C++ would do with it.
    """
    if not CONTRACTS:
        return a * b + c
    if isinstance(a, float) and isinstance(b, float) and isinstance(c, float):
        # A factor of one makes the product exact, and an exact product rounds once either
        # way: no call into the C library for a fill's weight of one or a unit width.
        return a * b + c if a == 1.0 or b == 1.0 else _scalar(a, b, c)
    if _numeric(a) and _numeric(b) and _numeric(c):
        return fma(a, b, c)
    return a * b + c


@overload
def fmuladdf(a: float, b: float, c: float) -> float: ...
@overload
def fmuladdf(a: Any, b: Any, c: Any) -> Any: ...
def fmuladdf(a: Any, b: Any, c: Any) -> Any:
    """:func:`fmuladd` of floats, rounded to a float as compiled ``float`` code rounds: once
    where the machine fuses, after the product and again after the sum where it does not."""
    if CONTRACTS and _numeric(a) and _numeric(b) and _numeric(c):
        return fmaf(a, b, c)
    return f32(f32(a * b) + c)


def _nearer_gaps(sums: Any) -> Any:
    """Half the gap from each sum to its nearer neighbour: the size a rounding away from it crosses.

    A power of two has half the gap below it that it has above, and is the only sum whose two
    sides differ. Moved a hair towards its smaller neighbour - by ``_NEAR``, less than half an
    ulp - it falls in the binade below and no other sum leaves its own, so the exponent field of
    the moved sum then says the gap of the *smaller* side: taking ``53`` off it gives half of
    that gap. The half is narrowed by the same hair again, so that the rounding of an error plus
    a bound cannot hide a step that ties.

    A sum with no gap to speak of - zero, a subnormal - has an exponent field too small to take
    ``53`` off and comes back negative, which :func:`_partings` reads as a candidate; a sum that
    is not finite has an error that is not a number, which it reads the same way.
    """
    moved = sums * _NEAR
    gaps: Any = ((moved.view(np.int64) & _EXPONENT) - _HALF_GAP).view(np.float64)
    gaps *= _NEAR
    return gaps


def _error_bounds(products: Any) -> Any:
    """The most each product's own rounding can have lost, over the whole array at once.

    Half an ulp of the product, ``_PRODUCT_ERROR`` times it, and at least the least subnormal -
    a product that went subnormal loses a share of the subnormal spacing, not of itself. A
    product at or past ``_HUGE_ERROR`` bounds itself to infinity: near the top of the exponent
    range a fused step may overflow where its plain sum did not, and the two-sum's own
    arithmetic stops being exact there, so every step with such a product is a candidate
    (:func:`_partings`). This depends on the products alone, so it is worked out once.
    """
    with np.errstate(all="ignore"):
        bound = np.abs(products)
        bound *= _PRODUCT_ERROR
        np.maximum(bound, _SUBNORMAL, out=bound)
        np.copyto(bound, np.inf, where=bound >= _HUGE_ERROR)
    return bound


def _partings(products: Any, bound: Any, before: Any, after: Any) -> Any:
    """Which of a window's steps *may* round differently when its product is fused.

    Write ``p`` for the product rounded, ``c`` for the total the step adds to and
    ``s = fl(p + c)`` for the sum it makes, which is the plain loop's step. Let ``e`` be what
    the product's rounding lost, ``h*l == p + e``, and ``t`` the exact error of the sum,
    ``p + c == s + t``, which the branch-free two-sum gives. The fused step is ``RN(s + t + e)``
    - the exact value rounded once - and it is not ``s`` only if ``t + e`` reaches half the gap
    from ``s`` to its neighbour on that side, since a tie goes to the even significand and so
    may go away from ``s``.

    Two bounds settle it without fusing the step. ``|e| <= bound`` (:func:`_error_bounds`), so
    ``|t| + bound >= |t + e|``. And ``|t|`` never exceeds the half gap it leans into, because
    ``s`` is the nearest double to ``p + c``: it is at most half the gap on the side of the
    exact value, whichever side that is. A step whose ``|t| + bound`` is under half the
    *smaller* of the two gaps therefore cannot round away from ``s``; every other step is a
    candidate, a false one costing one fused step where a missed one costs the answer.

    And a step is a candidate wherever those premises fail, which the comparison says by itself:
    a zero or subnormal sum comes back from :func:`_nearer_gaps` with a negative half gap, and a
    sum that is not finite with an error that is not a number, and neither of those is greater
    than ``|t| + bound`` - the NaN comparison is false, and the mask is the negation of it.
    """
    lost = after - before  # the sum's own error, by the branch-free two-sum
    reparsed = after - lost
    np.subtract(before, reparsed, out=reparsed)
    np.subtract(products, lost, out=lost)
    reparsed += lost
    np.abs(reparsed, out=reparsed)
    reparsed += bound  # |t| + the bound on |e|
    return ~(reparsed < _nearer_gaps(after))


def _parted(fused: float, plain: float) -> bool:
    """Whether a step fused once rounds away from its plain sum: a NaN for a NaN is not away."""
    return bool(fused != plain and not (math.isnan(fused) and math.isnan(plain)))


def _first_parting(
    heads: Any, lasts: Any, products: Any, bound: Any, before: Any, after: Any
) -> tuple[int, float]:
    """The first step of a window whose fused value is not its plain sum, and that value.

    ``-1`` and ``0.0`` when no step of the window parts, which is the usual answer: the
    candidate mask is generous, and what it flags is fused exactly here. The first candidate is
    fused on its own, which is where a fill's parting usually is; only when it does not part is
    the mask walked (:func:`_rest_parting`), because finding the positions in it costs more than
    a scalar step.
    """
    suspects = _partings(products, bound, before, after)
    first = int(np.argmax(suspects))
    if not suspects[first]:
        return -1, 0.0
    fused = _scalar(float(heads[first]), float(lasts[first]), float(before[first]))
    if _parted(fused, after[first]):
        return first, fused
    return _rest_parting(heads, lasts, before, after, np.flatnonzero(suspects))


def _rest_parting(heads: Any, lasts: Any, before: Any, after: Any, where: Any) -> tuple[int, float]:
    """The first parting of the candidates past the first one, which is known not to part.

    A few of them are fused one at a time - a call into the array algorithm costs more than a
    handful of scalar steps - and the rest of them as an array, so that a window where every
    step is a false candidate does not walk the whole of it in Python.
    """
    for index in where[1:_WALK].tolist():
        fused = _scalar(float(heads[index]), float(lasts[index]), float(before[index]))
        if _parted(fused, after[index]):
            return int(index), fused
    rest = where[_WALK:]
    if not len(rest):
        return -1, 0.0
    fused = _array_fma(heads[rest], lasts[rest], before[rest])
    kept = after[rest]
    parted = np.flatnonzero((fused != kept) & ~(np.isnan(fused) & np.isnan(kept)))
    if not len(parted):
        return -1, 0.0
    first = int(parted[0])
    return int(rest[first]), float(fused[first])


def _exact_products(heads: Any, lasts: Any) -> Any:
    """The products of a sum whose every step is exact, or ``None`` where one must be rounded.

    A factor of one rounds nothing: ``1.0 * v`` is ``v`` to the last bit, so the fused step is
    the plain sum step and the whole loop is ``numpy.add.accumulate``. It is asked once of the
    arrays rather than of each step, and the products are handed back to be summed.
    """
    if np.all(heads == 1.0):
        return lasts
    if np.all(lasts == 1.0):
        return heads
    return None


def accumulate(total: float, heads: Any, lasts: Any) -> float:
    """``total += heads[i] * lasts[i]`` for every ``i`` in turn, as compiled C++ runs that loop.

    Each step is one :func:`fmuladd`, so where the machine fuses, each sum is rounded once
    from the exact product - which no NumPy reduction does. It is still done an array at a
    time: the plain running sums are formed, only the steps that may round apart from them
    are found (:func:`_partings`) and fused one at a time, and the loop is walked on from the
    first one that did part. A step can only part from its plain sum while the total is not
    much bigger than what is added to it, so the walk is short however long the loop.

    A factor of one makes every product exact (:func:`_exact_products`), so a fill with no
    weight - every fill of a tree's ``fTsumwx`` - is the plain sum and nothing more.

    The window arithmetic is allowed to overflow and to go to NaN, which an infinity in the
    data does at once, so numpy's warnings are turned off once for the whole loop rather than
    once for each window - the windows of a fill that parts often are short, and a warning per
    window is not what a caller wants.
    """
    heads = np.asarray(heads, dtype=np.float64).ravel()
    lasts = np.asarray(lasts, dtype=np.float64).ravel()
    exact = _exact_products(heads, lasts)
    products = heads * lasts if exact is None else exact
    if heads.shape != products.shape:
        heads = np.broadcast_to(heads, products.shape)
    if lasts.shape != products.shape:
        lasts = np.broadcast_to(lasts, products.shape)
    if not CONTRACTS or exact is not None:
        return float(np.add.accumulate(np.concatenate(([total], products)))[-1])
    bound = _error_bounds(products)
    at, window = 0, _WINDOW
    with np.errstate(all="ignore"):
        while at < len(products):
            stop = min(len(products), at + window)
            partial = np.add.accumulate(np.concatenate(([total], products[at:stop])))
            first, fused = _first_parting(
                heads[at:stop],
                lasts[at:stop],
                products[at:stop],
                bound[at:stop],
                partial[:-1],
                partial[1:],
            )
            if first < 0:
                total, at, window = float(partial[-1]), stop, 2 * window
                continue
            total, at, window = fused, at + first + 1, max(_WINDOW, 2 * first)
    return float(total)


def accumulate_at(cells: Any, index: Any, heads: Any, lasts: Any) -> None:
    """``cells[index[i]] += heads[i] * lasts[i]`` for every ``i`` in turn: :func:`accumulate`
    for each cell, over the entries that land in it, as ``numpy.add.at`` adds the products."""
    index = np.asarray(index).ravel()
    heads = np.broadcast_to(np.asarray(heads, dtype=np.float64), index.shape)
    lasts = np.broadcast_to(np.asarray(lasts, dtype=np.float64), index.shape)
    if not CONTRACTS:
        np.add.at(cells, index, heads * lasts)
        return
    if not len(index):
        return
    order = np.argsort(index, kind="stable")
    found, starts = np.unique(index[order], return_index=True)
    for cell, entries in zip(found.tolist(), np.split(order, starts[1:]), strict=True):
        cells[cell] = accumulate(float(cells[cell]), heads[entries], lasts[entries])


try:
    _sys.modules[__name__] = _importlib.import_module("pymaths.contraction")
except ImportError:
    pass
