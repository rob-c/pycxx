"""The sine a compiler takes together with the cosine of the same angle, as a translation
calls it: where :mod:`pycxx.pairs` found the two side by side."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

from pycxx.std import cmath
from pycxx.std.sincos import sincos

__all__ = ["paired_sin"]


def paired_sin(x: Any) -> Any:
    """``sin(x)`` beside a ``cos(x)``: the combined call's sine of a number, and whatever
    ``sin`` makes of anything else - a complex number, or an array of a library's."""
    if isinstance(x, Real) and math.isfinite(x):
        return sincos(float(x))[0]
    return cmath.sin(x)
