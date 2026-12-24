"""``<cmath>`` with C's answers at the edges: ``nan`` and ``inf`` rather than exceptions.

``sqrt(-1)`` is ``nan`` in C and a ``ValueError`` in Python's :mod:`math`;
``log(0)`` is ``-inf``; ``exp(1000)`` is ``inf``; ``pow(0, -1)`` is ``inf``.
A macro that prints one of those prints what C prints. ``round`` rounds
halves away from zero as C's does (Python's rounds them to even), and
``abs`` of an integer stays an integer as ``std::abs`` keeps it.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable as Callable
from typing import Any as Any

import numpy as np

from . import stdlib as _stdlib

__all__ = [
    "sqrt",
    "cbrt",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log10",
    "log2",
    "log1p",
    "pow",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "fabs",
    "cabs",
    "floor",
    "ceil",
    "trunc",
    "cround",
    "fmod",
    "remainder",
    "hypot",
    "erf",
    "erfc",
    "tgamma",
    "lgamma",
    "isnan",
    "isinf",
    "isfinite",
    "isnormal",
    "copysign",
    "nextafter",
    "nexttoward",
    "fmin",
    "fmax",
    "fast_exp",
    "fast_log",
    "fast_sin",
    "fast_cos",
    "fast_tan",
    "fast_asin",
    "fast_acos",
    "fast_atan",
    "M_PI",
    "M_E",
    "M_SQRT2",
    "M_PI_2",
    "M_PI_4",
    "M_1_PI",
    "M_2_PI",
    "M_LN2",
    "M_LN10",
    "M_2_SQRTPI",
    "M_SQRT1_2",
    "M_LOG2E",
    "M_LOG10E",
    "NAN",
    "INFINITY",
    "HUGE_VAL",
]

M_PI = math.pi
M_E = math.e
M_SQRT2 = math.sqrt(2)
M_SQRT1_2 = math.sqrt(0.5)
M_PI_2 = math.pi / 2
M_PI_4 = math.pi / 4
M_1_PI = 1 / math.pi
M_2_PI = 2 / math.pi
M_2_SQRTPI = 2 / math.sqrt(math.pi)
M_LN2 = math.log(2)
M_LN10 = math.log(10)
M_LOG2E = 1 / math.log(2)
M_LOG10E = 1 / math.log(10)

NAN = float("nan")
INF = float("inf")
#: ``<math.h>``'s names for it.
INFINITY = HUGE_VAL = INF


#: A caller can preserve its own vector result type without an upward import.
VECTOR_RESULT: Callable[[Any], Any] = np.asarray


def set_vector_result(constructor: Callable[[Any], Any]) -> None:
    """Supply the result constructor for inputs carrying a C++ vector type name."""
    global VECTOR_RESULT
    VECTOR_RESULT = constructor


def _c(function: Callable[..., float], name: str) -> Callable[..., float]:
    def c_function(*args: Any) -> Any:
        if len(args) == 1 and type(args[0]) is float:
            # One number of the function's own type: what a formula's evaluation is, and
            # which the complex check and the conversion of the arguments change nothing by.
            return _plain_c(function, args[0])
        held = _complex_c(name, args)
        if held is not None:
            return held
        try:
            return function(*map(float, args))
        except ValueError:
            return NAN
        except OverflowError:
            return INF
        except TypeError:
            if not any(np.ndim(_numbers(arg)) for arg in args):
                raise
            return _elementwise(c_function, args)

    c_function.__name__ = name
    c_function.__doc__ = f"C's {name}: nan and inf where Python's would raise."
    return c_function


def _plain_c(function: Callable[[float], float], value: float) -> float:
    """One number's answer: nan and inf where Python's raises, as the C library gives them."""
    try:
        return function(value)
    except ValueError:
        return NAN
    except OverflowError:
        return INF


def _complex_c(name: str, args: tuple[Any, ...]) -> Any:
    """``std::NAME`` of a complex argument - which C++ finds by its type, not in ``<cmath>``.

    ``exp(z)`` of a ``std::complex<double>`` is ``std::exp(std::complex)`` in C++;
    here the arithmetic functions look for one of their arguments being a complex
    and answer as ``<complex>`` defines that function.
    """
    if name not in _stdlib.COMPLEX_NAMES:
        return None
    for value in args:
        if isinstance(value, _stdlib._Complex):
            return _stdlib.complex_math(name, *args)
    return None


def _numbers(value: Any) -> Any:
    """An ``RVec``'s or a vector's elements as an array; anything else as it is."""
    data = getattr(value, "data", None)
    return np.asarray(data()) if callable(data) and hasattr(value, "__cpp_name__") else value


def _elementwise(function: Callable[..., Any], args: tuple[Any, ...]) -> Any:
    """``F(v)`` of an ``RVec``: ``std::F`` of each element, as ``ROOT::VecOps`` defines it, in
    an ``RVec`` of the promoted type - ``float`` stays ``float``, integers become ``double``."""
    given = [np.asarray(_numbers(arg)) for arg in args]
    arrays = np.broadcast_arrays(*given)
    rows = zip(*(each.ravel().tolist() for each in arrays), strict=True)
    found = np.array([function(*row) for row in rows], dtype=_promoted(given))
    if not any(hasattr(arg, "__cpp_name__") for arg in args):
        return found.reshape(arrays[0].shape)
    return VECTOR_RESULT(found)


def _promoted(given: list[Any]) -> Any:
    """``PromoteType``: ``float`` if every collection is of floats, else ``double``."""
    collections = [each for each in given if each.ndim]
    return np.float32 if all(each.dtype == np.float32 for each in collections) else np.float64


def _logarithm(function: Callable[[float], float], name: str) -> Callable[[Any], float]:
    def c_log(value: Any) -> Any:
        held = _complex_c(name, (value,))
        if held is not None:
            return held
        if np.ndim(_numbers(value)):
            return _elementwise(c_log, (value,))
        number = float(value)
        if number == 0:
            return -INF
        if number < 0 or math.isnan(number):
            return NAN
        return function(number)

    c_log.__name__ = name
    return c_log


sqrt = _c(math.sqrt, "sqrt")
exp = _c(math.exp, "exp")
exp2 = _c(lambda x: 2.0**x, "exp2")
expm1 = _c(math.expm1, "expm1")
log = _logarithm(math.log, "log")
log10 = _logarithm(math.log10, "log10")
log2 = _logarithm(math.log2, "log2")
log1p = _c(math.log1p, "log1p")
sin = _c(math.sin, "sin")
cos = _c(math.cos, "cos")
tan = _c(math.tan, "tan")
asin = _c(math.asin, "asin")
acos = _c(math.acos, "acos")
atan = _c(math.atan, "atan")
atan2 = _c(math.atan2, "atan2")
sinh = _c(math.sinh, "sinh")
cosh = _c(math.cosh, "cosh")
tanh = _c(math.tanh, "tanh")
asinh = _c(math.asinh, "asinh")
acosh = _c(math.acosh, "acosh")
atanh = _c(math.atanh, "atanh")
fabs = _c(math.fabs, "fabs")
floor = _c(lambda x: float(math.floor(x)) if math.isfinite(x) else x, "floor")
ceil = _c(lambda x: float(math.ceil(x)) if math.isfinite(x) else x, "ceil")
trunc = _c(lambda x: float(math.trunc(x)) if math.isfinite(x) else x, "trunc")
fmod = _c(math.fmod, "fmod")
remainder = _c(math.remainder, "remainder")
hypot = _c(math.hypot, "hypot")
erf = _c(math.erf, "erf")
erfc = _c(math.erfc, "erfc")
tgamma = _c(math.gamma, "tgamma")
lgamma = _c(math.lgamma, "lgamma")
copysign = _c(math.copysign, "copysign")
fmin = _c(min, "fmin")
fmax = _c(max, "fmax")
#: ``nextafter`` and ``nexttoward``: the neighbouring number towards the second argument, which
#: C's two spellings agree on for the ``double`` a translation holds. ``np.nextafter`` gives it.
nextafter = _c(lambda x, y: float(np.nextafter(x, y)), "nextafter")
nexttoward = _c(lambda x, y: float(np.nextafter(x, y)), "nexttoward")


#: VDT's fast approximations, which ``ROOT::VecOps`` has as ``fast_exp`` and the rest: here
#: the C library's functions themselves, of which VDT's are within a few ulps - the same to
#: the six digits a stream writes.
fast_exp, fast_log, fast_sin, fast_cos = exp, log, sin, cos
fast_tan, fast_asin, fast_acos, fast_atan = tan, asin, acos, atan


def cbrt(value: Any) -> float:
    number = float(value)
    return math.copysign(abs(number) ** (1 / 3), number)


#: The types of a number C's functions take as it is: what needs no look for an ``RVec``.
NUMBERS = frozenset({int, float, bool, np.float64, np.float32, np.int64, np.int32})


def pow(base: Any, exponent: Any) -> Any:
    """``std::pow``: of a complex base ``<complex>``'s, else C's ``_pow``."""
    held = _complex_c("pow", (base, exponent))
    return _pow(base, exponent) if held is None else held


def _pow(base: Any, exponent: Any) -> Any:
    """C's ``pow``: always a double, ``inf`` for a zero to a negative power - of each element,
    for an ``RVec``."""
    plain = type(base) in NUMBERS and type(exponent) in NUMBERS
    if not plain and (np.ndim(_numbers(base)) or np.ndim(_numbers(exponent))):
        return _elementwise(_pow, (base, exponent))
    if float(base) == 0 and float(exponent) < 0:
        return INF
    try:
        return float(math.pow(float(base), float(exponent)))
    except ValueError:
        return NAN
    except OverflowError:
        return INF


def cabs(value: Any) -> Any:
    """``std::abs``: an integer's stays an integer, a number's is a double, a complex's is its
    magnitude, and an ``RVec``'s - ``ROOT::VecOps::abs`` - is of each element."""
    held = _complex_c("abs", (value,))
    if held is not None:
        return held
    if hasattr(value, "__array_ufunc__") and not isinstance(value, np.generic):
        return abs(value)
    if isinstance(value, int) or hasattr(value, "__index__"):
        return abs(int(value))
    return abs(float(value))


def cround(value: Any) -> float:
    """C's ``round``: halves go away from zero."""
    number = float(value)
    if not math.isfinite(number):
        return number
    return math.copysign(math.floor(abs(number) + 0.5), number)


def isnan(value: Any) -> bool:
    return math.isnan(float(value))


def isinf(value: Any) -> bool:
    return math.isinf(float(value))


def isfinite(value: Any) -> bool:
    return math.isfinite(float(value))


def isnormal(value: Any) -> bool:
    """``std::isnormal``: a finite number that is neither zero nor subnormal - one the
    machine's own arithmetic holds all its precision in, which is what ROOT asks of a
    quantised column's range before it spreads the column's bits over it."""
    number = abs(float(value))
    return number != 0.0 and math.isfinite(number) and number >= sys.float_info.min
