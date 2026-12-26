"""``std::numeric_limits``, the smart pointers and ``std::remove``, for ``ROOT.std``.

``std::numeric_limits<int>::min()`` is a number a macro uses as a sentinel
(df036); ``std::unique_ptr<RooArgSet>{p}`` holds an object the macro goes on
to use, which here is the object itself, Python keeping it while it is
used; ``std::remove(name)`` deletes a file, as C's ``remove`` does, zero
when it did. ``rand`` and ``srand`` are the C library's of macOS, which
ROOT's suite is set up for: the Park-Miller "minimal standard" generator,
seeded with 1, so a program drawing from it draws the numbers it does there.
"""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Callable as Callable
from typing import Any as Any
from typing import ClassVar as ClassVar

import numpy as np

from pycxx.platform import active as _platform_active

from .cerrno import failed
from .cerrno import strerror as strerror
from .strings import npos as _npos

#: The standard's typedefs as the platform in force spells them: a variant's alternative is
#: written with C++'s own names, so ``std::int32_t`` and ``int`` are the one alternative, and
#: a file that normalises a name spells the other. :mod:`pycxx.ctype` has the same table for
#: the emitters; this module cannot import it, since the ctype a declaration reads asks the
#: dialect, which is built on this runtime.
_TYPEDEFS: dict[str, str] = _platform_active().typedefs()

#: Python's own ``hash``, which :class:`hash` - one of ``ROOT.std``'s names - would
#: otherwise shadow in this module, where ``integral_constant`` hashes its value.
_builtin_hash = hash

__all__ = ["numeric_limits", "remove", "rename", "getenv", "smart_pointer", "rand", "srand",
           "RAND_MAX", "complex_type", "atomic_type", "integral_constant", "true_type",
           "false_type", "norm", "conj", "polar", "regex", "regex_constants", "regex_error",
           "regex_match", "regex_search", "regex_replace", "bad_any_cast", "smatch",
           "regex_iterator", "sregex_iterator", "optional", "nullopt", "bad_optional_access",
           "variant", "bad_variant_access", "holds_alternative", "get_if", "forward",
           "labs", "llabs", "div", "div_t", "ldiv", "ldiv_t", "lldiv", "lldiv_t",
           "byte", "to_integer"]

#: ``RAND_MAX``: the largest number ``rand`` gives.
RAND_MAX = 0x7FFFFFFF
#: ``rand``'s state: the last number it gave, or the seed.
_RAND_STATE = [1]


def getenv(name: Any) -> str | None:
    """``std::getenv``: the environment variable's value, or ``None`` (null) if unset."""
    return os.environ.get(str(name))


def srand(seed: Any) -> None:
    """``srand``: ``rand`` started again from ``seed``."""
    _RAND_STATE[0] = int(seed) & 0xFFFFFFFF


def rand() -> int:
    """``rand``: the next of the macOS C library's numbers, from 0 to ``RAND_MAX``.

    ``x = 16807 x mod (2^31 - 1)`` by Schrage's method, as its ``do_rand``
    computes it, with a zero state taken as 123459876.
    """
    state = _RAND_STATE[0] or 123459876
    high, low = divmod(state, 127773)
    made = 16807 * low - 2836 * high
    if made < 0:
        made += 0x7FFFFFFF
    _RAND_STATE[0] = made
    return made % (RAND_MAX + 1)

#: The NumPy type of each C++ arithmetic type ``numeric_limits`` is asked of, as the
#: platform in force has them - :mod:`pycxx.platform` is the authority. On the reference
#: platform, LP64 macOS on ARM64, ``char`` is signed, ``wchar_t`` a signed 32-bit integer
#: and ``long double`` the same as ``double``; a 32-bit platform's ``long`` and
#: ``size_t``, and an ILP16 machine's ``int``, are that platform's.
_KINDS = _platform_active().dtypes()

#: The members of ``numeric_limits<T>`` that are functions, ``epsilon()``; the rest are
#: constants, ``digits``.
FUNCTIONS = frozenset(
    "min max lowest epsilon round_error infinity quiet_NaN signaling_NaN denorm_min".split()
)


def _floating(info: Any) -> dict[str, Any]:
    """The members of ``numeric_limits`` of an IEEE floating type, from NumPy's description."""
    digits = int(info.nmant) + 1
    return {
        "min": float(info.tiny),
        "max": float(info.max),
        "lowest": -float(info.max),
        "epsilon": float(info.eps),
        "round_error": 0.5,
        "infinity": math.inf,
        "quiet_NaN": math.nan,
        "signaling_NaN": math.nan,
        "denorm_min": float(info.smallest_subnormal),
        "digits": digits,
        "digits10": int(info.precision),
        "max_digits10": math.ceil(digits * math.log10(2) + 1),
        "is_signed": True,
        "is_integer": False,
        "is_exact": False,
        "has_infinity": True,
        "has_quiet_NaN": True,
        "has_signaling_NaN": True,
        "is_iec559": True,
        "is_modulo": False,
        "min_exponent": int(info.minexp) + 1,
        "max_exponent": int(info.maxexp),
        "min_exponent10": math.ceil(math.log10(float(info.tiny))),
        "max_exponent10": math.floor(math.log10(float(info.max))),
    }


def _integral(kind: Any) -> dict[str, Any]:
    """The members of ``numeric_limits`` of an integer type, ``bool`` among them."""
    low: Any
    high: Any
    nothing: Any
    if kind == np.bool_:
        low, high, digits, signed, nothing = False, True, 1, False, False
    else:
        info = np.iinfo(kind)
        low, high, nothing = int(info.min), int(info.max), 0
        signed = low < 0
        digits = info.bits - signed
    found: dict[str, Any] = dict.fromkeys(
        "epsilon round_error infinity quiet_NaN signaling_NaN denorm_min".split(), nothing
    )
    found.update(dict.fromkeys(
        "max_digits10 min_exponent max_exponent min_exponent10 max_exponent10".split(), 0
    ))  # fmt: skip
    found.update(min=low, max=high, lowest=low, digits=digits, is_signed=signed)
    found.update(digits10=int(digits * math.log10(2)), is_integer=True, is_exact=True)
    found.update(dict.fromkeys("has_infinity has_quiet_NaN has_signaling_NaN is_iec559".split(),
                               False))  # fmt: skip
    found["is_modulo"] = not signed and kind != np.bool_
    return found


def limits_of(kind: Any) -> dict[str, Any]:
    """Every member of ``numeric_limits`` of the arithmetic type whose NumPy type is ``kind``."""
    dtype = np.dtype(kind)
    members = _floating(np.finfo(dtype)) if dtype.kind == "f" else _integral(dtype.type)
    members.update(radix=2, is_specialized=True, is_bounded=True)
    return members


def limit(name: str, member: str) -> Any:
    """``std::numeric_limits<name>::member``, for a C++ arithmetic type spelled canonically -
    or ``None`` when ``name`` is not one or ``member`` not one of its members."""
    kind = _KINDS.get(name)
    return None if kind is None else limits_of(kind).get(member)


class _Limits:
    """``std::numeric_limits<T>``: the range and precision of one arithmetic type."""

    def __init__(self, kind: Any) -> None:
        for member, value in limits_of(kind).items():
            setattr(self, member, (lambda value=value: value) if member in FUNCTIONS else value)


class _NumericLimits:
    """``std.numeric_limits``: ``numeric_limits['int']`` is ``numeric_limits<int>``."""

    def __getitem__(self, kind: Any) -> _Limits:
        name = " ".join(str(getattr(kind, "__name__", kind)).replace("std::", "").split())
        if isinstance(kind, type) and kind in (int, float, bool):
            name = {int: "int", float: "double", bool: "bool"}[kind]
        if name not in _KINDS:
            raise TypeError(f"std::numeric_limits is of an arithmetic type, not {name!r}")
        return _Limits(_KINDS[name])


#: ``std.numeric_limits``.
numeric_limits = _NumericLimits()


class _SmartPointer:
    """``std::unique_ptr<T>`` and ``std::shared_ptr<T>``: what they hold is the object."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getitem__(self, kind: Any) -> _SmartPointer:
        return self

    def __call__(self, held: Any = None) -> Any:
        return held

    def __repr__(self) -> str:
        return f"<std.{self._name} template>"


def smart_pointer(name: str) -> _SmartPointer:
    return _SmartPointer(name)


class _Complex:
    """``std::complex<T>``: a real part and an imaginary one, and C++'s arithmetic on them.

    The parts are kept at the width the template was asked for - a
    ``complex<float>`` keeps single-precision parts, which is what a file of one
    holds - and every operator answers what ``std::complex`` answers: the four
    rules, the two mixed with a number, the comparisons, and ``real``/``imag``
    with and without an argument.
    """

    __slots__ = ("_real", "_imag")
    #: How C++ spells this one, which each class made by :func:`complex_type` sets.
    __cpp_name__ = "complex<double>"
    #: The type of each part, as NumPy's scalar type: ``numpy.float32`` for ``complex<float>``.
    part: Any = np.float64

    def __init__(self, real: Any = 0.0, imag: Any = 0.0) -> None:
        held = getattr(real, "_real", None)
        if held is not None:  # complex(other), or complex(other, 0)
            real, imag = real._real, real._imag
        self._real, self._imag = self.part(real), self.part(imag)

    def _part(self, value: Any) -> tuple[Any, Any]:
        """Another complex's two parts, or a real number's."""
        held = getattr(value, "_real", None)
        return (held, value._imag) if held is not None else (value, 0.0)

    def real(self, value: Any = None) -> Any:
        """``real()``: the real part - or, given one, the complex with that part set."""
        if value is None:
            return _number(self._real)
        self._real = self.part(value)
        return None

    def imag(self, value: Any = None) -> Any:
        if value is None:
            return _number(self._imag)
        self._imag = self.part(value)
        return None

    def __complex__(self) -> complex:
        return complex(float(self._real), float(self._imag))

    def __abs__(self) -> float:
        """``std::abs(z)``: the magnitude."""
        return float(math.hypot(float(self._real), float(self._imag)))

    def _made(self, real: Any, imag: Any) -> _Complex:
        made = object.__new__(type(self))
        made._real, made._imag = self.part(real), self.part(imag)
        return made

    def __add__(self, other: Any) -> _Complex:
        real, imag = self._part(other)
        return self._made(self._real + real, self._imag + imag)

    __radd__ = __add__

    def __sub__(self, other: Any) -> _Complex:
        real, imag = self._part(other)
        return self._made(self._real - real, self._imag - imag)

    def __rsub__(self, other: Any) -> _Complex:
        real, imag = self._part(other)
        return self._made(real - self._real, imag - self._imag)

    def __mul__(self, other: Any) -> _Complex:
        real, imag = self._part(other)
        made = self._made
        return made(self._real * real - self._imag * imag, self._real * imag + self._imag * real)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> _Complex:
        real, imag = self._part(other)
        size = real * real + imag * imag
        return self._made((self._real * real + self._imag * imag) / size,
                          (self._imag * real - self._real * imag) / size)

    def __neg__(self) -> _Complex:
        return self._made(-self._real, -self._imag)

    def __pos__(self) -> _Complex:
        return self

    def __iadd__(self, other: Any) -> _Complex:
        real, imag = self._part(other)
        self._real, self._imag = self.part(self._real + real), self.part(self._imag + imag)
        return self

    def __isub__(self, other: Any) -> _Complex:
        real, imag = self._part(other)
        self._real, self._imag = self.part(self._real - real), self.part(self._imag - imag)
        return self

    def __eq__(self, other: object) -> bool:
        real, imag = self._part(other)
        return bool(self._real == real and self._imag == imag)

    def __ne__(self, other: object) -> bool:
        return not self == other

    __hash__ = None  # type: ignore[assignment]

    def __str__(self) -> str:
        """As ``operator<<`` prints one: ``(1,2)``."""
        return f"({float(self._real):g},{float(self._imag):g})"

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} {self}>"


def _number(value: Any) -> Any:
    """A stored part as Python's number, not NumPy's."""
    return value.item() if isinstance(value, np.generic) else value


def _parts(value: Any) -> tuple[float, float]:
    """A complex's two parts as Python's floats, which the functions of ``<complex>`` use."""
    return float(value._real), float(value._imag)


def complex_math(name: str, *args: Any) -> Any:
    """``std::NAME`` of a complex argument, as ``<complex>`` defines it.

    C++ finds these overloads by the type of their argument - ``exp(z)`` of a
    ``complex<double>`` is ``std::exp(std::complex)``, not the C library's - so
    the arithmetic functions dispatch here when one of their arguments is a
    complex, and answer in the same width the argument was.
    """
    found = COMPLEX_MATH.get(name)
    if found is None:
        raise AttributeError(f"xrdroot has no std::{name} of a std::complex")
    return found(args[0], args[1:])


def _magnitude(first: Any, rest: tuple[Any, ...]) -> Any:
    return math.hypot(*_parts(first))


def _norm(first: Any, rest: tuple[Any, ...]) -> Any:
    real, imag = _parts(first)
    return real * real + imag * imag


def _argument(first: Any, rest: tuple[Any, ...]) -> Any:
    return math.atan2(*reversed(_parts(first)))


def _conjugate(first: Any, rest: tuple[Any, ...]) -> Any:
    real, imag = _parts(first)
    return first._made(real, -imag)


def _exponential(first: Any, rest: tuple[Any, ...]) -> Any:
    real, imag = _parts(first)
    size = math.exp(real)
    return first._made(size * math.cos(imag), size * math.sin(imag))


def _logarithm(first: Any, rest: tuple[Any, ...]) -> Any:
    real, imag = _parts(first)
    size = math.hypot(real, imag)
    return first._made(math.log(size) if size else -math.inf, math.atan2(imag, real))


def _logarithm_ten(first: Any, rest: tuple[Any, ...]) -> Any:
    return _logarithm(first, rest) / math.log(10.0)


def _square_root(first: Any, rest: tuple[Any, ...]) -> Any:
    return _exponential(_logarithm(first, rest) / 2.0, ())


def _power(first: Any, rest: tuple[Any, ...]) -> Any:
    """``pow(z, w)``: ``exp(w log z)``, of a real or a complex exponent."""
    exponent, base = rest[0], _logarithm(first, ())
    if hasattr(exponent, "_real"):
        return _exponential(base * exponent, ())
    return _exponential(base._made(base._real * float(exponent), base._imag * float(exponent)), ())


def _trigonometry(first: Any, rest: tuple[Any, ...]) -> Any:
    """``sin(z)``: ``(sin x cosh y, cos x sinh y)`` - and ``cos``, which is the pair swapped."""
    sine = COMPLEX_NAMES_SINE[rest[0]] if rest else "sin"
    real, imag = _parts(first)
    one = math.sin(real) if sine == "sin" else math.cos(real)
    two = math.cos(real) if sine == "sin" else -math.sin(real)
    return first._made(one * math.cosh(imag), two * math.sinh(imag))


def _hyperbolic(first: Any, rest: tuple[Any, ...]) -> Any:
    """``sinh(z)``: ``(sinh x cos y, cosh x sin y)`` - and ``cosh``, the pair swapped."""
    sine = COMPLEX_NAMES_HYPERBOLIC[rest[0]] if rest else "sinh"
    real, imag = _parts(first)
    one = math.sinh(real) if sine == "sinh" else math.cosh(real)
    two = math.cosh(real) if sine == "sinh" else math.sinh(real)
    return first._made(one * math.cos(imag), two * math.sin(imag))


def _tangent(first: Any, rest: tuple[Any, ...]) -> Any:
    """``tan(z)``: ``sin z / cos z`` and, for ``tanh``, ``sinh z / cosh z``."""
    hyperbolic = rest[0] == "tanh" if rest else False
    pair = ("sinh", "cosh") if hyperbolic else ("sin", "cos")
    top = COMPLEX_MATH[pair[0]](first, ())
    return top / COMPLEX_MATH[pair[1]](first, ())


#: What each function of ``<complex>`` is here: the name ``<cmath>`` has for it, and the
#: function that answers it. A complex argument is what sends a call here.
COMPLEX_MATH: dict[str, Callable[[Any, tuple[Any, ...]], Any]] = {
    "abs": _magnitude, "norm": _norm, "arg": _argument, "conj": _conjugate,
    "exp": _exponential, "log": _logarithm, "log10": _logarithm_ten,
    "sqrt": _square_root, "pow": _power,
    "sin": lambda first, rest: _trigonometry(first, ("sin",)),
    "cos": lambda first, rest: _trigonometry(first, ("cos",)),
    "tan": lambda first, rest: _tangent(first, ("tan",)),
    "sinh": lambda first, rest: _hyperbolic(first, ("sinh",)),
    "cosh": lambda first, rest: _hyperbolic(first, ("cosh",)),
    "tanh": lambda first, rest: _tangent(first, ("tanh",)),
}  # fmt: skip

#: The two of each pair of the trigonometric and hyperbolic functions.
COMPLEX_NAMES_SINE = {"sin": "sin", "cos": "cos"}
COMPLEX_NAMES_HYPERBOLIC = {"sinh": "sinh", "cosh": "cosh"}


def norm(value: Any) -> Any:
    """``std::norm(z)``: the squared magnitude of a complex - of a real number, its square.

    The arithmetic functions of ``<cmath>`` reach the complex ones by the type of
    their argument, but ``std::norm`` has no such neighbour: a translated
    ``std::norm(c)`` is a call here, so the complex is found by looking at it.
    """
    if isinstance(value, _Complex):
        return complex_math("norm", value)
    number = float(value)
    return number * number


def conj(value: Any) -> Any:
    """``std::conj(z)``: the complex with the imaginary part's sign turned over.

    C++'s overload of a real number makes a complex of it first, as this does.
    """
    if isinstance(value, _Complex):
        return complex_math("conj", value)
    return complex_math("conj", complex_type("double")(value))


def polar(rho: Any, theta: Any = 0.0) -> Any:
    """``std::polar(rho, theta)``: the complex of that magnitude at that angle.

    The width follows the magnitude, as C++'s overloads do: a single-precision
    magnitude gives a ``complex<float>`` with single-precision parts.
    """
    narrow = isinstance(rho, np.floating) and np.dtype(type(rho)).itemsize == 4
    width = "float" if narrow else "double"
    size, angle = float(rho), float(theta)
    return complex_type(width)(size * math.cos(angle), size * math.sin(angle))


#: The functions of ``<complex>`` a complex argument dispatches to
#: :func:`complex_math` for, by the name ``<cmath>``'s function has.
COMPLEX_NAMES = frozenset({"exp", "log", "log10", "sqrt", "pow", "sin", "cos", "tan", "sinh",
                           "cosh", "tanh", "abs", "norm", "arg", "conj"})  # fmt: skip


#: What each C++ name a complex is asked for keeps its parts in, and how C++ spells it.
COMPLEX_PARTS: dict[str, tuple[Any, str]] = {
    "int": (np.int32, "int"),
    "float": (np.float32, "float"),
    "double": (np.float64, "double"),
    "long double": (np.float64, "long double"),
}


#: What NumPy calls each width a template may be asked for, as C++ spells it.
NUMPY_NAMES: dict[str, str] = {"float32": "float", "float64": "double", "int8": "char",
                               "uint8": "unsigned char", "int16": "short",
                               "uint16": "unsigned short", "int32": "int",
                               "uint32": "unsigned int", "int64": "long", "uint64": "unsigned long",
                               "bool": "bool"}  # fmt: skip


def _cxx_name(kind: Any) -> str:
    """A template argument's C++ name, whether it came as a name or as a NumPy type."""
    if isinstance(kind, str):
        return kind
    if isinstance(kind, np.dtype):
        name: str = kind.name
        return NUMPY_NAMES.get(name, name)
    if isinstance(kind, type) and issubclass(kind, np.generic):
        scalar: str = np.dtype(kind).name
        return NUMPY_NAMES.get(scalar, scalar)
    return str(getattr(kind, "__name__", kind))


#: The one class made for each template argument set, so that either spelling is the class.
_COMPLEX_CLASSES: dict[str, type] = {}
_ATOMIC_CLASSES: dict[str, type] = {}


def complex_type(kind: Any) -> type:
    """``std::complex<float>`` and its kin: the class of that name keeping that width.

    The integer specialisation is an extension used by existing C++ libraries.
    """
    spelled = _cxx_name(kind)
    known = COMPLEX_PARTS.get(spelled)
    if known is None:
        raise TypeError(
            f"std::complex<{spelled}> is not a complex this kit has. "
            "Use int, float, double or long double.")
    part, name = known
    if name not in _COMPLEX_CLASSES:
        members = {"part": part, "__cpp_name__": f"complex<{name}>"}
        _COMPLEX_CLASSES[name] = type(f"complex<{name}>", (_Complex,), {"__slots__": (), **members})
    return _COMPLEX_CLASSES[name]


class _Atomic:
    """``std::atomic<T>``: a value read and written whole, as C++'s atomics are.

    Nothing here runs two threads through one atomic - xrdroot's event loops are
    one thread, or processes - so what is kept is the value and the operations
    C++ names for it, so that a program counting in a lambda counts.
    """

    __slots__ = ("_value",)
    #: How C++ spells this one, which each class made by :func:`atomic_type` sets.
    __cpp_name__ = "atomic<int>"
    #: The type of the value: Python's ``int``, or ``float``, or ``bool``.
    value_type: Any = int
    #: A cell's word for "``*p`` reads ``.value``", which is what an atomic is read through.
    _cint_cell = True

    def __init__(self, value: Any = 0) -> None:
        self._value = self.value_type(value)

    @property
    def value(self) -> Any:
        """``operator T()`` and ``*p``: the value as it is now."""
        return self._value

    @value.setter
    def value(self, value: Any) -> None:
        self._value = self.value_type(value)

    def load(self, order: Any = None) -> Any:
        del order
        return self._value

    def store(self, value: Any, order: Any = None) -> None:
        del order
        self._value = self.value_type(value)

    def assigned(self, value: Any) -> Any:
        """``a = v``: the value stored, which is what C++'s ``operator=`` gives back."""
        self.store(value)
        return self._value

    def exchange(self, value: Any) -> Any:
        """``exchange(v)``: the value it had, with ``v`` in its place."""
        old, self._value = self._value, self.value_type(value)
        return old

    def fetch_add(self, value: Any = 1, order: Any = None) -> Any:
        del order
        old, self._value = self._value, self.value_type(self._value + value)
        return old

    def fetch_sub(self, value: Any = 1) -> Any:
        old, self._value = self._value, self.value_type(self._value - value)
        return old

    def compare_exchange_strong(self, expected: Any, desired: Any) -> bool:
        """``std::atomic::compare_exchange_strong``: store ``desired`` if still ``expected``.

        C++ takes ``expected`` by reference and, when the exchange fails, writes the value
        the atomic was seen to hold into it. The call the translation writes hands the
        variable over as a cell for exactly that, so a cell's value is compared and written
        back; a plain value, which is all a hand-written call can pass, is only compared -
        Python gives the callee no way back to the caller's variable.
        """
        cell = hasattr(expected, "value")
        held = expected.value if cell else expected
        if self._value != held:
            if cell:
                expected.value = self._value
            return False
        self._value = self.value_type(desired)
        return True

    def compare_exchange_weak(self, expected: Any, desired: Any) -> bool:
        """``std::atomic::compare_exchange_weak``: the strong one's answer. C++ allows a
        weak exchange to fail for no reason, and nothing here fails for none."""
        return self.compare_exchange_strong(expected, desired)

    def __iadd__(self, value: Any) -> _Atomic:
        self._value = self.value_type(self._value + value)
        return self

    def __isub__(self, value: Any) -> _Atomic:
        self._value = self.value_type(self._value - value)
        return self

    def __add__(self, value: Any) -> Any:
        return self._value + value

    __radd__ = __add__

    def __sub__(self, value: Any) -> Any:
        return self._value - value

    def __rsub__(self, value: Any) -> Any:
        return value - self._value

    def __mul__(self, value: Any) -> Any:
        return self._value * value

    __rmul__ = __mul__

    def __truediv__(self, value: Any) -> Any:
        return self._value / value

    def __lt__(self, value: Any) -> bool:
        return bool(self._value < value)

    def __le__(self, value: Any) -> bool:
        return bool(self._value <= value)

    def __gt__(self, value: Any) -> bool:
        return bool(self._value > value)

    def __ge__(self, value: Any) -> bool:
        return bool(self._value >= value)

    def __int__(self) -> int:
        return int(self._value)

    def __index__(self) -> int:
        return int(self._value)

    def __float__(self) -> float:
        return float(self._value)

    def __bool__(self) -> bool:
        return bool(self._value)

    def __eq__(self, other: object) -> bool:
        return bool(self._value == getattr(other, "_value", other))

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} {self._value!r}>"


#: The value type ``std::atomic<T>`` keeps for each C++ arithmetic name.
ATOMIC_VALUES: dict[str, Any] = {
    "bool": bool, "char": int, "signed char": int, "unsigned char": int,
    "short": int, "unsigned short": int, "int": int, "unsigned int": int,
    "long": int, "unsigned long": int, "long long": int, "unsigned long long": int,
    "float": float, "double": float,
}  # fmt: skip


def atomic_type(kind: Any) -> type:
    """``std::atomic<int>`` and its kin: the class of that name keeping that value.

    ``std::atomic_int`` and the other ``std::atomic_*`` spellings are the same
    classes, so one made through either name is the one class.
    """
    spelled = _cxx_name(kind)
    if spelled.startswith("atomic_"):  # ``std::atomic_int`` is ``std::atomic<int>``
        spelled = spelled[len("atomic_"):]
    elif spelled.startswith("atomic<") and spelled.endswith(">"):
        spelled = spelled[len("atomic<"):-1]
    name = f"atomic<{spelled}>"
    if name not in _ATOMIC_CLASSES:
        members = {"value_type": ATOMIC_VALUES.get(spelled, int), "__cpp_name__": name}
        _ATOMIC_CLASSES[name] = type(name, (_Atomic,), {"__slots__": (), **members})
    return _ATOMIC_CLASSES[name]


class _Forwarded:
    """What ``std::forward_as_tuple`` gives: the arguments, kept for the constructor that
    reads them - which is how a ``std::map`` of ``std::unique_ptr`` is filled, the key and
    the value each built from their own tuple."""

    __slots__ = ("_values",)

    def __init__(self, *values: Any) -> None:
        self._values = tuple(values)

    def __iter__(self) -> Any:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index: int) -> Any:
        return self._values[index]

    def __repr__(self) -> str:
        return f"<tuple {self._values!r}>"


def forward_as_tuple(*values: Any) -> _Forwarded:
    """``std::forward_as_tuple(values...)``: the values as the tuple a constructor reads."""
    return _Forwarded(*values)


class _Tag:
    """A tag C++ only ever passes: the type is the argument, the value says nothing."""

    __slots__ = ("__cpp_name__",)

    def __init__(self, name: str) -> None:
        self.__cpp_name__ = name

    def __repr__(self) -> str:
        return f"<{self.__cpp_name__} tag>"


#: What an empty ``std::any`` holds: no Python value can be it, so ``has_value`` can tell.
_EMPTY = object()


def kind_of(value: Any) -> str:
    """The C++ spelling of a Python value's type, as ``std::any::type`` names it."""
    if isinstance(value, AnyValue):
        return value.kind or "void"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "double"
    if isinstance(value, str):
        return "string"
    return type(value).__name__


class AnyValue:
    """``std::any``: one value of any type, kept with the type it was made as.

    ``std::any_cast<T>(a)`` is ``std.any_cast['T'](a)`` here, converting what it holds to ``T``
    as the cast does, and ``std::make_any<T>(args)`` is ``std.make_any['T'](args)``.
    """

    def __init__(self, value: Any = _EMPTY, kind: str = "") -> None:
        self._value = value
        self._kind = kind

    @property
    def kind(self) -> str:
        """The C++ spelling of the held type, or ``""`` for an empty any."""
        return self._kind

    @property
    def held(self) -> Any:
        """The value itself, empty or not: what ``TPython::Exec`` reads to fill another any."""
        return self._value

    def has_value(self) -> bool:
        return self._value is not _EMPTY

    def reset(self) -> None:
        self._value, self._kind = _EMPTY, ""

    def type(self) -> Any:
        """``std::any::type``: the held type's name, or ``void`` when it holds nothing."""
        return _Tag(self._kind or "void")

    def value(self) -> Any:
        if not self.has_value():
            raise RuntimeError("std::any::value: this any holds nothing; give it a value first")
        return self._value

    def set(self, value: Any, kind: str = "") -> None:
        """Hold ``value``: what ``TPython::Exec`` writes into the any the C++ side handed it."""
        self._value, self._kind = value, kind or kind_of(value)

    def __bool__(self) -> bool:
        return self.has_value()

    def __repr__(self) -> str:
        held = "empty" if not self.has_value() else f"{self._kind} {self._value!r}"
        return f"<std::any {held}>"


_TYPE_CONVERTERS = {"int": int, "long": int, "double": float, "float": float, "bool": bool,
                    "string": str, "std::string": str}


def _held_kind(value: Any) -> str:
    """The C++ kind a value held in a ``std::any`` is, as its own ``type()`` names it."""
    return kind_of(value).replace("std::", "")


class bad_any_cast(TypeError):
    """``std::bad_any_cast``: what ``std::any_cast`` throws when the any does not hold
    the type asked for - an empty any answers it too - which a translated
    ``catch (const std::bad_any_cast&)`` is waiting to catch."""

    def what(self) -> str:
        return "std::bad_any_cast"


class _AnyCast:
    """``std::any_cast<T>(a)``: ``std.any_cast['T'](a)``, giving T's value back.

    The cast is a cast, not a conversion: an any holding one type does not silently
    give another, so asking for one raises ``std::bad_any_cast``, as C++'s does.
    """

    def __getitem__(self, kind: str) -> Callable[..., Any]:
        def cast(held: Any) -> Any:
            if isinstance(held, AnyValue):
                if not held.has_value():
                    raise bad_any_cast(f"std::any_cast<{kind}> of an empty std::any")
                value, kept = held.held, held.kind.replace("std::", "")
            else:
                value, kept = held, _held_kind(held)
            if kept != kind.replace("std::", ""):
                raise bad_any_cast(f"std::any_cast<{kind}> of an any holding {kept}")
            converter = _TYPE_CONVERTERS.get(kind)
            return converter(value) if converter is not None else value

        return cast


class _MakeAny:
    """``std::make_any<T>(args)``: ``std.make_any['T'](args)``, an any holding a T."""

    def __getitem__(self, kind: str) -> Callable[..., Any]:
        def make(*args: Any) -> AnyValue:
            value = args[0] if len(args) == 1 else args
            return AnyValue(value, kind)

        return make


#: ``std::any_cast<T>`` and ``std::make_any<T>``: the subscript names ``T``.
any_cast = _AnyCast()
make_any = _MakeAny()


def remove(path: Any) -> int:
    """C's ``remove``: the file deleted, and 0 - or -1, if there was none to delete."""
    try:
        os.remove(str(path))
    except OSError as error:
        failed(error)
        return -1
    return 0


def rename(old: Any, new: Any) -> int:
    """C's ``rename``: the file given another name, and 0 - or -1, if it could not be."""
    try:
        os.replace(str(old), str(new))
    except OSError as error:
        failed(error)
        return -1
    return 0


class integral_constant:
    """``std::integral_constant``: a type that stands for a value a template chooses on.

    A ROOT test writes ``struct IsCollectionProxy<X> : std::true_type {}`` - the base says the
    specialisation is the true one - so the base has to be a class here, with the value it stands
    for reachable as ``value``, by ``bool``, and by calling it, as ``std::integral_constant`` is.
    """

    #: The value this type is, which a subclass fixes.
    value: Any = 0

    def __bool__(self) -> bool:
        return bool(bool(self.value))

    def __call__(self) -> Any:
        return self.value

    def __eq__(self, other: object) -> bool:
        if isinstance(other, type) and issubclass(other, integral_constant):
            return bool(self.value == other.value)
        return bool(self.value == other)

    def __hash__(self) -> int:
        return _builtin_hash(self.value)


class true_type(integral_constant):
    """``std::true_type``: ``integral_constant<bool, true>``."""

    value = True


class false_type(integral_constant):
    """``std::false_type``: ``integral_constant<bool, false>``."""

    value = False


class _FunctorBase:
    """``std::unary_function``/``binary_function``: the typedefs a functor inherits.

    ``<functional>`` had them before C++17, and ROOT's older code derives from them:
    ``struct IsOdd : public std::binary_function<int, int, bool>``. What a base gives is
    three names - ``first_argument_type``, ``second_argument_type``, ``result_type`` -
    which here answer the type each bracket named, as text, because a translated class is
    one class whatever its base was instantiated with.
    """

    #: The typedef names this base carries, in the order its brackets give them.
    names: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def __class_getitem__(cls, arguments: Any) -> type:
        given = arguments if isinstance(arguments, tuple) else (arguments,)
        made = dict(zip(cls.names, given, strict=False))
        return type(cls.__name__, (cls,), {**made, "_cxx_layout_": (cls.__name__, (), ())})


class binary_function(_FunctorBase):
    """``std::binary_function<A, B, R>``: a binary functor's three typedefs."""

    names = ("first_argument_type", "second_argument_type", "result_type")


class unary_function(_FunctorBase):
    """``std::unary_function<A, R>``: a unary functor's two typedefs."""

    names = ("argument_type", "result_type")


class _TemplateAlias:
    """A standard template whose every instance is one Python thing: ``allocator``, ``hash``.

    ``std::allocator<int>`` in Python is the class itself - nothing of an allocator's
    arithmetic is observable in a macro here, and what a program does with one is call
    ``construct``/``destroy``/``address``, which the one class answers.
    """

    #: What a bracket's argument names, as the one class's ``value_type``, and a call's answer.
    def __class_getitem__(cls, kind: Any) -> type:
        made: dict[str, Any] = {"value_type": kind,
                                "_cxx_layout_": (cls.__name__, (), ())}
        return type(cls.__name__, (cls,), made)


class allocator(_TemplateAlias):
    """``std::allocator<T>``: ``construct``, ``destroy``, ``address`` and the raw sizes."""

    value_type: Any = "void"

    def address(self, item: Any) -> Any:
        """``address(x)``: where ``x`` is, which for an object is the object."""
        return item

    def construct(self, where: Any, *value: Any) -> Any:
        """``construct(p, args...)``: ``*p`` made, which is what ``p`` holds written afresh."""
        if not value:
            return where
        made = value[0]
        if hasattr(where, "value"):
            where.value = made
        return made

    def destroy(self, where: Any) -> None:
        """``destroy(p)``: nothing here - Python frees what it made."""
        return None

    def allocate(self, count: Any) -> list[Any]:
        """``allocate(n)``: ``n`` uninitialised elements, which ``deallocate`` gives back."""
        return [None] * int(count)

    def deallocate(self, memory: Any, count: Any = 0) -> None:
        """``deallocate(p, n)``: the memory handed back."""
        return None

    def max_size(self) -> int:
        """``max_size()``: as many elements as a Python list addresses."""
        return 2**31 - 1

    def __call__(self, *args: Any) -> Any:
        """``allocator<T>()`` and a rebound ``allocator<U>` used as an allocator."""
        return self


class hash(_TemplateAlias):
    """``std::hash<T>``: ``hash(x)`` - what ``unordered_map``'s default hasher computes."""

    def __call__(self, value: Any) -> int:
        return int(_builtin_hash(value))


class _InitializerList(list):  # type: ignore[type-arg]
    """``std::initializer_list<T>``: a list whose elements are built as ``T``."""

    __slots__ = ()
    kind: Any = None

    def __init__(self, items: Any = ()) -> None:
        from .containers import _element

        super().__init__(_element(self.kind, item) for item in items)


class initializer_list(_TemplateAlias):
    """``std::initializer_list<T>``: the list a braced argument becomes here."""

    def __class_getitem__(cls, kind: Any) -> type:
        from .containers import element_type

        element = element_type(kind) if isinstance(kind, str) else kind
        return type(f"initializer_list<{kind}>", (_InitializerList,), {"kind": element})


class char_traits(_TemplateAlias):
    """``std::char_traits<char>``: the character functions a string is built on."""

    def length(self, text: Any) -> int:
        return len(str(text))

    def compare(self, first: Any, second: Any, count: Any = None) -> int:
        """``compare(a, b, n)``: C's ``strncmp`` of the two, three ways."""
        left, right = str(first), str(second)
        if count is not None:
            left, right = left[: int(count)], right[: int(count)]
        return (left > right) - (left < right)

    def eq(self, first: Any, second: Any) -> bool:
        return bool(first == second)

    def lt(self, first: Any, second: Any) -> bool:
        return bool(first < second)

    def find(self, text: Any, character: Any, *rest: Any) -> int:
        """``find(s, c, pos)``: where the character is, or ``npos``."""
        wanted = chr(character) if isinstance(character, int) else str(character)
        found = str(text).find(wanted, *rest)
        return found if found >= 0 else _npos

    def to_char_type(self, code: Any) -> str:
        return chr(int(code))


class basic_string(_TemplateAlias):
    """``std::basic_string<char>``: Python's ``str``, which is what a string is here."""

    def __class_getitem__(cls, kind: Any) -> type:
        return str


class tuple_type:
    """``std::tuple<Ts...>``: the values in order, each read by ``std::get``.

    A tuple is a Python ``tuple`` here - what ``std::make_tuple`` answers - and ``std::get``
    indexes it, so a ``std::tuple<int,double> t(1, 2.0)`` is ``(1, 2.0)``.
    """

    def __new__(cls, *values: Any) -> Any:
        return values

    @classmethod
    def __class_getitem__(cls, kinds: Any) -> type:
        return cls


class auto_ptr:
    """``std::auto_ptr<T>``: the pointer it holds, as ``std::unique_ptr`` is here.

    It was removed from C++17 and ROOT's older macros still name it; what a program does
    with one is ``*p``, ``p->x`` and ``p.get()``, all of which are the object itself.
    """

    def __new__(cls, *values: Any) -> Any:
        return values[0] if values else None

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        return cls


def terminate() -> None:
    """``std::terminate()``: the program ends, as C++'s does - here by ``SystemExit``."""
    raise SystemExit("std::terminate called")


class bad_alloc(MemoryError):
    """``std::bad_alloc``: ``what()`` says its name, as C++'s does."""

    def what(self) -> str:
        return "std::bad_alloc"


class _IteratorTag:
    """``std::input_iterator_tag`` and its kin: an iterator's category, read and compared."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<{self.name}>"

    def __str__(self) -> str:
        return self.name


input_iterator_tag = _IteratorTag("input_iterator_tag")
output_iterator_tag = _IteratorTag("output_iterator_tag")
forward_iterator_tag = _IteratorTag("forward_iterator_tag")
bidirectional_iterator_tag = _IteratorTag("bidirectional_iterator_tag")
random_access_iterator_tag = _IteratorTag("random_access_iterator_tag")


class reverse_iterator:
    """``std::reverse_iterator<It>``: an iterator walked backwards.

    ``rbegin()`` of a container here is ``__reversed__``, so what a macro dereferences is
    the element the wrapped position names - the value it holds, made when it was built.
    """

    def __init__(self, value: Any = None) -> None:
        self._held = value

    def __iter__(self) -> Any:
        return reversed(self._held) if self._held is not None else iter(())

    def __next__(self) -> Any:
        return next(iter(self))

    def base(self) -> Any:
        return self._held

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        return cls


class enable_shared_from_this:
    """``std::enable_shared_from_this<T>``: ``shared_from_this()`` answers the object itself.

    This kit's ``shared_ptr`` is the object it holds, so a class deriving from this one
    hands itself back - which is what a macro then stores in a ``shared_ptr`` anyway.
    """

    def shared_from_this(self) -> Any:
        return self

    weak_from_this = shared_from_this


class cv_status:
    """``std::cv_status``: what a timed wait answers - ``no_timeout`` or ``timeout``."""

    no_timeout = "no_timeout"
    timeout = "timeout"


#: ``std::max_align_t``: the widest alignment, which is a ``long double``'s here.
max_align_t = 16
#: ``std::align_val_t``: an over-aligned ``new``'s alignment, which a value carries.
align_val_t = int


class _Placeholder:
    """``std::placeholders::_1``: the argument a bound call hands the n-th parameter."""

    def __init__(self, number: int) -> None:
        self.number = number

    def __repr__(self) -> str:
        return f"_ {self.number}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Placeholder) and other.number == self.number

    def __hash__(self) -> int:
        return _builtin_hash(("std::placeholder", self.number))


class _Placeholders:
    """``std::placeholders``: ``_1`` to ``_9``, the arguments a ``std::bind`` fills in."""

    def __getattr__(self, name: str) -> Any:
        if len(name) == 2 and name[0] == "_" and name[1].isdigit():
            return _Placeholder(int(name[1]))
        raise AttributeError(f"std::placeholders has no member {name!r}")


placeholders = _Placeholders()


def bind(target: Any, *bound: Any) -> Callable[[Any], Any]:
    """``std::bind(f, a, _1, ...)``: a callable of the arguments the placeholders name.

    A bound argument that is not a placeholder is the value given; ``_1`` is the call's
    first argument, ``_2`` its second, and the arguments a call supplies that no
    placeholder names are ignored, as C++'s ``bind`` ignores them.
    """

    def bound_call(*supplied: Any) -> Any:
        filled = [
            supplied[arg.number - 1] if isinstance(arg, _Placeholder) else arg for arg in bound
        ]
        return target(*filled)

    return bound_call


#: ``std::__shared_ptr``: libc++'s spelling of ``shared_ptr``, which a header names.
__shared_ptr = smart_pointer("shared_ptr")


#: ``std::nano``: the ``std::ratio`` of one thousand-millionth, which a duration scales by.
nano = ("nano", 1, 1000000000)
#: ``std::micro`` and its kin, for the durations ROOT's macros spell.
micro = ("micro", 1, 1000000)
milli = ("milli", 1, 1000)
kilo = ("kilo", 1000, 1)


class iterator:
    """``std::iterator<Category, T, Distance, Pointer, Reference>``: an iterator's typedefs.

    What a derived iterator reads off it is the category and the value type, both of which
    answer the brackets' arguments here, as a translated class is one class.
    """

    iterator_category: Any = "random_access_iterator_tag"
    value_type: Any = "void"
    difference_type: Any = "long"
    pointer: Any = "void*"
    reference: Any = "void&"

    @classmethod
    def __class_getitem__(cls, arguments: Any) -> type:
        given = arguments if isinstance(arguments, tuple) else (arguments,)
        names = ("iterator_category", "value_type", "difference_type", "pointer", "reference")
        made = dict(zip(names, given, strict=False))
        return type(cls.__name__, (cls,), {**made, "_cxx_layout_": (cls.__name__, (), ())})


#: ``std::random_access_iterator``: the C++20 concept's name, which a base here answers as
#: the tag its instances are - a macro derives from it and reads nothing back.
random_access_iterator = random_access_iterator_tag


class regex:
    """``std::regex``: an ECMAScript pattern, matched through Python's ``re``.

    ``std::regex_replace(text, re, fmt)`` and ``regex_search`` are the two a ROOT macro
    actually calls; the replacement's ``$1`` groups are C++'s spelling of ``\\1`` here.
    The pattern is translated from the ECMAScript grammar C++ reads to what Python's
    ``re`` means - :func:`_ecmascript` - and one that is not an ECMAScript expression
    raises C++'s own exception, :class:`regex_error`, rather than Python's.
    """

    def __init__(self, pattern: Any = "", *rest: Any) -> None:
        self.pattern = str(pattern)
        flags = 0
        for flag in rest:  # ``std::regex("abc", std::regex_constants::icase)``
            flags |= int(flag)
        self._compiled = _compiled(self.pattern, flags)

    def __repr__(self) -> str:
        return f"std::regex({self.pattern!r})"


class regex_constants:
    """``std::regex_constants``: the flags a ``std::regex`` is made with, and the error
    codes a :class:`regex_error` carries.

    The values are this runtime's own - C++ leaves the numbers to the implementation -
    but the names are the standard's, and a flag a translated ``std::regex("abc",
    std::regex_constants::icase)`` hands over is one of them.
    """

    #: The syntax flags.
    icase = 0x0001
    nosubs = 0x0002
    optimize = 0x0004
    collate = 0x0008
    multiline = 0x0010
    #: The grammar a pattern is written in; ECMAScript, C++'s default, is the one kept.
    ECMAScript = 0x0100
    basic = 0x0200
    extended = 0x0400
    awk = 0x0800
    grep = 0x1000
    egrep = 0x2000
    #: The ``error_type`` codes, as a ``std::regex_error``'s ``code()`` hands them back.
    error_collate = 0x1001
    error_ctype = 0x1002
    error_escape = 0x1003
    error_backref = 0x1004
    error_brack = 0x1005
    error_paren = 0x1006
    error_brace = 0x1007
    error_badrepeat = 0x1008
    error_complexity = 0x1009
    error_stack = 0x100A


class regex_error(ValueError):
    """``std::regex_error``: what a pattern that is not an ECMAScript expression throws.

    Python's ``re`` raises its own ``re.error``, whose type no translated program
    names; the exception a ``std::regex`` construction raises is this one, with the
    ``error_type`` code C++'s carries and the ``what()`` its catch reads.
    """

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"std::regex_error: {message}")

    def what(self) -> str:
        """``e.what()``: the sentence, as the C++ exception's own does."""
        return self.message


#: Python's reason a pattern would not compile, to the ``std::regex_error`` it is: the
#: ``error_type`` code, and the sentence C++'s exception says.
_ERROR_CODES: tuple[tuple[str, int, str], ...] = (
    ("unterminated character set", regex_constants.error_brack,
     "The expression contained mismatched [ and ]."),
    ("missing ), unterminated subpattern", regex_constants.error_paren,
     "The expression contained mismatched ( and )."),
    ("unbalanced parenthesis", regex_constants.error_paren,
     "The expression contained mismatched ( and )."),
    ("nothing to repeat", regex_constants.error_badrepeat,
     "A repetition was not preceded by a valid regular expression."),
    ("multiple repeat", regex_constants.error_badrepeat,
     "A repetition was not preceded by a valid regular expression."),
    ("bad character range", regex_constants.error_brack,
     "The expression contained an invalid character range."),
    ("bad escape", regex_constants.error_escape,
     "The expression contained an invalid escaped character, or a trailing escape."),
    ("invalid group reference", regex_constants.error_backref,
     "The expression contained an invalid back reference."),
    ("invalid group name", regex_constants.error_backref,
     "The expression contained an invalid back reference."),
)  # fmt: skip

#: The rest: a pattern Python refuses for a reason the table does not name is still
#: not an ECMAScript expression, and the sentence says what Python found wrong with it.
_ERROR_FALLBACK = (regex_constants.error_escape,
                   "The expression was not a valid ECMAScript pattern")
#: The sentence for an escape the grammar does not have, wherever it is found.
_TRAILING_ESCAPE = "The expression contained an invalid escaped character, or a trailing escape."


#: ECMAScript's character classes - ASCII there, where Python's are every Unicode
#: digit and word character - as Python spells each of them.
_CLASSES = {"d": "[0-9]", "D": "[^0-9]", "w": "[0-9A-Za-z_]", "W": "[^0-9A-Za-z_]"}
#: The same two, spelt to sit inside a character class, where the negated ones cannot.
_IN_CLASSES = {"d": "0-9", "w": "0-9A-Za-z_"}


def _ecmascript(pattern: str, multiline: bool = False) -> str:
    """The Python pattern an ECMAScript pattern means.

    The grammar ``std::regex`` reads is ECMAScript; Python's ``re`` differs in three
    constructs a pattern can spell: the ``\\cX`` control escapes, which Python has
    no escape for, the ``\\d`` and ``\\w`` classes, which are ASCII there and the
    whole Unicode range here, and ``$``, which here also matches before a trailing
    newline. Each is turned into what the grammar means; everything else passes.
    """
    out: list[str] = []
    index, size = 0, len(pattern)
    in_class = False
    while index < size:
        char = pattern[index]
        following = pattern[index + 1] if index + 1 < size else ""
        if char == "\\":
            if not following:
                raise regex_error(
                    *_ERROR_FALLBACK, f" - a trailing escape at the end of {pattern!r}")
            if following == "c" and not in_class:
                # ``\cA``: the control character, A - 0x40, which Python cannot spell.
                after = pattern[index + 2] if index + 2 < size else ""
                if not after.isalpha():
                    raise regex_error(regex_constants.error_escape, _TRAILING_ESCAPE)
                out.append("\\x%02x" % (ord(after.upper()) - 0x40))
                index += 3
                continue
            if following in _CLASSES:
                inside = _IN_CLASSES.get(following)
                if in_class and inside is not None:
                    out.append(inside)
                elif in_class:
                    out.append(char + following)  # ``\D``/``\W`` in a class: Python's own
                else:
                    out.append(_CLASSES[following])
                index += 2
                continue
            out.append(char + following)
            index += 2
            continue
        if not in_class and char == "$":
            out.append(char if multiline else "\\Z")  # not also before a trailing newline
            index += 1
            continue
        if char == "[":
            in_class = True
        elif char == "]":
            in_class = False
        out.append(char)
        index += 1
    return "".join(out)


def _compiled(pattern: str, flags: int = 0) -> Any:
    """The Python pattern C++'s ECMAScript spelling means, under its syntax flags."""
    import re as _re

    grammar = flags & (regex_constants.ECMAScript | regex_constants.basic
                       | regex_constants.extended | regex_constants.awk
                       | regex_constants.grep | regex_constants.egrep)
    if grammar not in (0, regex_constants.ECMAScript):
        raise TypeError("std::regex keeps the ECMAScript grammar C++ reads by default; "
                        "the pattern was written in another")
    spelling = _re.IGNORECASE if flags & regex_constants.icase else 0
    multiline = bool(flags & regex_constants.multiline)
    if multiline:
        spelling |= _re.MULTILINE
    try:
        return _re.compile(_ecmascript(pattern, multiline), spelling)
    except _re.error as why:
        for text, code, sentence in _ERROR_CODES:
            if text in str(why):
                raise regex_error(code, sentence) from why
        raise regex_error(*_ERROR_FALLBACK, f": {why}") from why


class smatch:
    """``std::smatch``: what a ``std::regex_match`` or ``std::regex_search`` found.

    Each of ``m[0]``, ``m.str(i)`` and ``m.position(i)`` names one sub_match - the
    whole match for 0 - and one that took no part names the empty text, as C++'s
    converts to when it is read. The regex iterators are these with a step: an
    iterator is the match it stands on, and ``++`` moves to the next one.
    """

    __slots__ = ("_found",)

    def __init__(self) -> None:
        #: What a filling call found, or ``None`` while nothing has - the state C++'s
        #: ``ready()`` reads, which a default-constructed match_results is without.
        self._found: Any = None

    def _store(self, found: Any) -> None:
        """The match a filling ``regex_match``/``regex_search`` found, or ``None`` if none."""
        self._found = found

    def ready(self) -> bool:
        """``ready()``: has a match been filled into this one?"""
        return self._found is not None

    def size(self) -> int:
        """``size()``: how many sub_matches there are - one more than the pattern's groups."""
        found = self._found
        return 0 if found is None else len(found.groups()) + 1

    def empty(self) -> bool:
        return self.size() == 0

    def str(self, group: Any = 0) -> str:
        """``str(i)``: the sub_match's text - the empty one where it took no part."""
        found = self._found
        if found is None:
            return ""
        return found.group(int(group)) or ""

    def position(self, group: Any = 0) -> int:
        """``position(i)``: where the sub_match begins, or -1 without a match."""
        found = self._found
        return -1 if found is None else found.start(int(group))

    def length(self, group: Any = 0) -> int:
        """``length(i)``: how many characters the sub_match covers."""
        found = self._found
        return 0 if found is None else found.end(int(group)) - found.start(int(group))

    def __getitem__(self, group: Any) -> str:
        """``m[i]``: the sub_match, read as its text."""
        return self.str(group)

    def __len__(self) -> int:
        return self.size()

    def __bool__(self) -> bool:
        return self._found is not None

    def __eq__(self, other: object) -> bool:
        """Two are the same match: both without one, or the same span of the same text -
        which is how an iterator reads as the end the loop stops at."""
        if not isinstance(other, smatch):
            return NotImplemented
        if self._found is None or other._found is None:
            return self._found is None and other._found is None
        return (self._found.re, self._found.start(), self._found.end()) == (
            other._found.re, other._found.start(), other._found.end())

    def __ne__(self, other: object) -> bool:
        equal = smatch.__eq__(self, other)
        return True if not isinstance(equal, bool) else not equal

    __hash__ = None  # type: ignore[assignment]

    def __str__(self) -> str:
        return self.str(0)

    def __repr__(self) -> str:
        return f"<std::smatch {self.str(0)!r}>"


class regex_iterator(smatch):
    """``std::regex_iterator`` - and ``std::sregex_iterator``, its string spelling - a
    match, and a step to the next one.

    The translated loop makes one of the text's two ends and the pattern, steps it
    with ``it += 1``, and stops at one made of nothing; ``*it`` reads as the iterator
    itself, which is why this is an :class:`smatch` the step has been taken on.
    """

    __slots__ = ("_compiled", "_text", "_stop")

    def __init__(self, *args: Any) -> None:
        super().__init__()
        if not args:  # ``std::sregex_iterator end;``: the end every step stops at
            self._compiled, self._text, self._stop = None, "", 0
            return
        text, start, stop, compiled = _match_range(args)
        self._text, self._stop = text, stop
        self._compiled = compiled
        self._found = compiled.search(text, start, stop)

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        """``std::regex_iterator<string::iterator>``: the iterator over any character range."""
        return cls

    def __iadd__(self, steps: Any) -> regex_iterator:
        """``++it``: on to the next match - past an empty one, as C++'s step does."""
        for _ in range(int(steps)):
            if self._found is None:
                break
            after = self._found.end()
            if after == self._found.start():  # an empty match: past it, or C++ would loop
                after += 1
            self._found = None if after > self._stop else self._compiled.search(self._text, after,
                                                                                self._stop)
        return self


#: ``std::sregex_iterator``: C++'s own name for the iterator over a string's matches.
sregex_iterator = regex_iterator


def _match_range(args: tuple[Any, ...]) -> tuple[str, int, int, Any]:
    """The text, the two ends and the compiled pattern of an iterator's arguments.

    The two ends arrive as the positions they are in a string the runtime still
    holds - or, when the translation could only pass the positions, they arrive
    alone, which no iterator can step over: that is named rather than guessed at.
    """
    text = next((found for found in args if isinstance(found, str)), None)
    compiled = next((found._compiled for found in args if isinstance(found, regex)), None)
    if text is None or compiled is None:
        raise TypeError("std::regex_iterator was given the two ends of the string as "
                        "positions; the string itself did not reach the runtime")
    given = [found for found in args if isinstance(found, int)]
    start = given[0] if given else 0
    stop = given[1] if len(given) > 1 else len(text)
    return text, start, stop, compiled


def _of(expression: Any) -> Any:
    """The compiled pattern a call was given - a ``std::regex``'s, or a pattern string's."""
    return expression._compiled if isinstance(expression, regex) else _compiled(str(expression))


def regex_search(text: Any, expression: Any, *rest: Any) -> bool:
    """``std::regex_search(text, re)``: does the pattern match anywhere in the text? -
    or, with a match between, ``(text, m, re)``, the match is filled."""
    if rest:  # (text, m, re): the match the C++ call fills with what it found
        found = _of(rest[0]).search(str(text))
        expression._store(found)
        return found is not None
    return _of(expression).search(str(text)) is not None


def regex_match(text: Any, expression: Any, *rest: Any) -> bool:
    """``std::regex_match(text, re)``: does the pattern match the whole text? - or, with
    a match between, ``(text, m, re)``, the match is filled."""
    if rest:  # (text, m, re): the match the C++ call fills with what it found
        found = _of(rest[0]).fullmatch(str(text))
        expression._store(found)
        return found is not None
    return _of(expression).fullmatch(str(text)) is not None


def regex_replace(text: Any, expression: Any, replacement: Any, *rest: Any) -> str:
    """``std::regex_replace(text, re, fmt)``: the text with every match replaced.

    C++'s format string names the whole match ``$&`` and a group ``$1``; a group the pattern
    has not got is replaced by nothing, as C++ replaces it.
    """
    import re as _re

    compiled = _of(expression)
    spelled = str(replacement)

    def replaced(found: Any) -> str:
        def part(match: Any) -> str:
            name = match.group(1)
            if name == "&":
                return str(found.group(0))
            try:
                return str(found.group(int(name)) or "")
            except (IndexError, _re.error):
                return ""

        return str(_re.sub(r"\$(&|\d+)", part, spelled))

    return str(compiled.sub(replaced, str(text)))


#: --- <optional>, <variant> and <utility>'s forward ----------------------------------


class bad_optional_access(RuntimeError):
    """``std::bad_optional_access``: what reading the value of an optional without one
    throws, which a translated ``catch`` takes as any other exception."""

    def what(self) -> str:
        return "std::bad_optional_access"


class bad_variant_access(RuntimeError):
    """``std::bad_variant_access``: what asking a variant for an alternative it does
    not hold throws, which ``std::get`` and a translated ``catch`` share."""

    def what(self) -> str:
        return "std::bad_variant_access"


def _string_member(name: str) -> Callable[..., Any] | None:
    """The C++ member ``name`` of a string held in an optional, as a callable of it.

    ``o->size()`` arrives as ``o.size()`` - the optional receives the call, not the
    string - so this answers the members the emitter would have rewritten had the
    string itself been the receiver, from the runtime's own string functions.
    """
    from . import strings as _strings

    if name in ("size", "length"):
        return lambda held, *rest: len(held)
    if name == "empty":
        return lambda held, *rest: len(held) == 0
    if name in ("c_str", "data"):
        return lambda held, *rest: held
    if name == "compare":
        return _strings.strcmp
    if name == "at":
        return _strings.char_at
    if name == "front":
        return lambda held, *rest: _strings.char_at(held, 0)
    if name == "back":
        return lambda held, *rest: _strings.char_at(held, len(held) - 1)
    if name == "starts_with":
        return lambda held, other: held.startswith(other)
    if name == "ends_with":
        return lambda held, other: held.endswith(other)
    if name == "contains":
        return lambda held, other: other in held
    found = getattr(_strings, name, None)  # substr, find, rfind, the find_*_of four
    return found if callable(found) else None


class optional:
    """``std::optional<T>``: a value, or none - read through the name as the value is.

    A translated ``std::optional<int> o;`` constructs one of ``optional['int']``;
    ``*o`` reads as the optional itself, so it converts and reaches the held
    value's members as the value does, which is what ``o->size()`` asks. The store
    ``o = 7`` lands in place - ``assigned`` - as the atomic's does, keeping the one
    object every read of the name goes on using.
    """

    __slots__ = ("_value",)

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type:
        """``optional['int']``: the class, whatever the held type is named."""
        return cls

    def __init__(self, *values: Any) -> None:
        self._value: Any = values[0] if values else _EMPTY

    def has_value(self) -> bool:
        """``has_value()``: does this one hold a value?"""
        return self._value is not _EMPTY

    def value(self) -> Any:
        """``value()``: the held value - ``bad_optional_access`` where there is none."""
        if self._value is _EMPTY:
            raise bad_optional_access("std::optional::value of an optional without a value")
        return self._value

    def value_or(self, other: Any) -> Any:
        """``value_or(x)``: the held value, or ``x`` where there is none."""
        return other if self._value is _EMPTY else self._value

    def assigned(self, value: Any) -> Any:
        """``o = v``: the value stored in place, which is what C++'s ``operator=`` gives."""
        self._value = value
        return self._value

    #: The store ``assign_into`` drives, which the references' in-place rule looks for.
    _assign = assigned

    def reset(self) -> None:
        """``reset()``: the value given up, as C++'s does."""
        self._value = _EMPTY

    def __bool__(self) -> bool:
        return self.has_value()

    def __eq__(self, other: object) -> bool:
        """Two optionals are equal when their held values are - or a value and one."""
        if isinstance(other, optional):
            if self._value is _EMPTY or other._value is _EMPTY:
                return self._value is _EMPTY and other._value is _EMPTY
            return bool(self._value == other._value)
        if self._value is _EMPTY:
            return False
        return bool(self._value == other)

    def __ne__(self, other: object) -> bool:
        equal = optional.__eq__(self, other)
        return True if not isinstance(equal, bool) else not equal

    __hash__ = None  # type: ignore[assignment]

    def __str__(self) -> str:
        return "" if self._value is _EMPTY else str(self._value)

    def __int__(self) -> int:
        """``*o`` of a number-holding optional, which a read as a number converts to."""
        return int(self.value())

    def __float__(self) -> float:
        """``*o`` of a floating-point-holding optional, as a float read converts to."""
        return float(self.value())

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> optional:
        """``T b = a;`` of an optional: the value it holds is copied, as C++'s copies it.

        ``copy.deepcopy`` is what the runtime makes of a copy constructor, so an optional
        handed to a variant's ``operator=`` copies what it holds rather than sharing the
        object - and an empty optional is the one sentinel, not a new object.
        """
        made = optional.__new__(self.__class__)
        made._value = self._value if self._value is _EMPTY else _copied(self._value)
        return made

    def __getattr__(self, name: str) -> Any:
        """``o->member``: the held value's member, which the arrow reaches - a held
        string's C++ members among them, as the emitter would have answered them.

        A name of Python's own is never the held value's: ``copy`` asks an object for its
        ``__deepcopy__`` and ``__setstate__`` while it is still being made, with no slot
        filled, and lending the held value's answer to those would answer for an object
        that is not this one.
        """
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            held = object.__getattribute__(self, "_value")
        except AttributeError:  # an object being made, whose slot is not filled yet
            raise AttributeError(name) from None
        if held is _EMPTY:
            raise AttributeError(f"std::optional without a value has no member {name!r}")
        if isinstance(held, str):
            member = _string_member(name)
            if member is not None:
                return lambda *rest, _member=member, _held=held: _member(_held, *rest)
        return getattr(held, name)

    def __repr__(self) -> str:
        held = "empty" if self._value is _EMPTY else repr(self._value)
        return f"<std::optional {held}>"


#: ``std::nullopt``: the empty optional, the one value every empty optional equals.
nullopt = optional()


#: What each C++ arithmetic and string kind is in Python, as a variant matches them.
_VARIANT_KINDS: dict[str, Any] = {
    "char": str, "signed char": int, "unsigned char": int, "short": int, "unsigned short": int,
    "int": int, "unsigned int": int, "long": int, "unsigned long": int,
    "long long": int, "unsigned long long": int, "bool": bool,
    "float": float, "double": float, "long double": float,
    "string": str, "std::string": str, "wstring": str, "std::wstring": str,
}  # fmt: skip

#: The zero of the kind a variant's first alternative names, for a default-made one.
_VARIANT_ZEROES: dict[str, Any] = {
    "bool": False, "int": 0, "unsigned int": 0, "long": 0, "unsigned long": 0,
    "long long": 0, "unsigned long long": 0, "short": 0, "unsigned short": 0,
    "char": "", "signed char": 0, "unsigned char": 0,
    "float": 0.0, "double": 0.0, "long double": 0.0,
    "string": "", "std::string": "", "wstring": "", "std::wstring": "",
}  # fmt: skip

#: The one class made for each set of a variant's alternatives, so either spelling is it.
_VARIANT_CLASSES: dict[tuple[str, ...], type] = {}


#: What a stored number is called in the classes the containers here build: a column of
#: ``std::int8_t`` and one of ``char`` are the same numpy ``int8``, so the class an element
#: is named for is a ``vector<char>`` either way - and an alternative a file spells
#: ``std::int8_t`` is that class.
_STORED_AS = {"signed char": "char"}


def _kind_parts(kind: str) -> tuple[str, tuple[str, ...]]:
    """An alternative's spelling as its class's name and the arguments it takes, both of
    C++'s own spelling - ``std::optional<std::int32_t>`` is ``('optional', ('int',))``."""
    text = kind.strip()
    while text.startswith("std::"):
        text = text[len("std::"):]
    stand_in = _TYPEDEFS.get(kind.strip()) or _TYPEDEFS.get(text)
    if stand_in is not None:  # ``std::int32_t`` is ``int``: one alternative, two spellings
        return _kind_parts(stand_in)
    head, sep, rest = text.partition("<")
    if not sep or not rest.endswith(">"):
        return _STORED_AS.get(head, head), ()
    return (head, tuple(_spelled_argument(arg) for arg in _arguments(rest[:-1])))


def _spelled_argument(arg: str) -> str:
    """A template argument as C++ spells it, its typedefs written out and its namespaces gone."""
    head, args = _kind_parts(arg)
    return head if not args else f"{head}<{','.join(args)}>"


def _arguments(text: str) -> list[str]:
    """A template argument list's arguments, split at the commas between them."""
    found: list[str] = []
    depth, start = 0, 0
    for index, character in enumerate(text):
        depth += (character == "<") - (character == ">")
        if character == "," and depth == 0:
            found.append(text[start:index])
            start = index + 1
    return [*found, text[start:]]


def _same_kind(one: str, other: str) -> bool:
    """Are two alternative spellings one C++ type - the typedefs C++ looks through, and the
    arguments only compared where both spell them?"""
    head, args = _kind_parts(one)
    other_head, other_args = _kind_parts(other)
    if head != other_head:
        return False
    return not args or not other_args or args == other_args


def _same_alternatives(one: tuple[str, ...], other: tuple[str, ...]) -> bool:
    """Are two alternative lists one C++ type's - ``std::optional<int32_t>`` and
    ``std::optional<int>`` the same, as C++'s own typedefs make them?"""
    if len(one) != len(other):
        return False
    return all(_same_kind(mine, theirs) for mine, theirs in zip(one, other, strict=True))


def _holds_kind(kind: str, value: Any) -> bool:
    """Is ``value`` of the C++ kind ``kind`` names - as a variant's alternative matches it?"""
    head, args = _kind_parts(kind)
    found = None if args else (_VARIANT_KINDS.get(kind) or _VARIANT_KINDS.get(head))
    if found is not None:
        if found is int:  # a bool is no integer alternative, as C++ keeps them apart
            return isinstance(value, int) and not isinstance(value, bool)
        return isinstance(value, found)
    # A class alternative - ``std::optional<int>``, ``std::variant<int, float>`` - is the
    # class the value already is: the typedefs are looked through, as C++ looks through them.
    return _same_kind(kind, kind_of(value))


class variant:
    """``std::variant<Ts...>``: one of its alternatives, with the one it holds named.

    A translated ``std::variant<int, double> v = 3;`` constructs one of
    ``variant['int', 'double']``; the questions C++ asks - ``index()``,
    ``holds_alternative``, ``get``, ``get_if`` - read the alternative the held
    value is, and the store lands in place, as the optional's does.
    """

    __slots__ = ("_value", "_kind")

    #: The alternatives as the brackets spelled them, which the one class made sets.
    alternatives: tuple[str, ...] = ()

    @classmethod
    def __class_getitem__(cls, kinds: Any) -> type:
        """``variant['int', 'double']``: the one class of those alternatives."""
        given = kinds if isinstance(kinds, tuple) else (kinds,)
        key = tuple(str(kind) for kind in given)
        if key not in _VARIANT_CLASSES:
            name = "variant<{}>".format(",".join(kind.replace("std::", "") for kind in key))
            _VARIANT_CLASSES[key] = type(name, (variant,), {"alternatives": key,
                                                            "__slots__": ()})
        return _VARIANT_CLASSES[key]

    def __init__(self, *values: Any) -> None:
        if not values:  # ``std::variant<int, double> v;``: the first alternative, zeroed
            first = self.alternatives[0]
            self._kind, self._value = first, _VARIANT_ZEROES.get(first.replace("std::", ""))
            return
        self._kind, self._value = self._taken(values[0])

    def _taken(self, value: Any) -> tuple[str | None, Any]:
        """The alternative ``value`` puts in this variant, and the value itself.

        A variant of the same alternatives - of the one C++ type, however a file spells the
        typedefs in it - is copied by the alternative *it* holds, which is what C++'s copy
        constructor and copy assignment both do. Anything else is the alternative its own
        class makes it, and two alternatives of one Python class are told apart in order.
        """
        if isinstance(value, variant) and _same_alternatives(value.alternatives,
                                                             self.alternatives):
            if value.kind is None:
                return None, None
            return self.alternatives[value.index()], value.held
        return self._alternative_of(value), value

    def _alternative_of(self, value: Any) -> str:
        """The alternative the value is, among this variant's - or a refusal of them all."""
        for kind in self.alternatives:
            if _holds_kind(kind, value):
                return kind
        spelled = ",".join(kind.replace("std::", "") for kind in self.alternatives)
        raise TypeError(f"std::variant<{spelled}> holds no alternative of {kind_of(value)}")

    @property
    def held(self) -> Any:
        """The value itself, which ``std::get`` reads and a cell hands on."""
        return self._value

    @property
    def kind(self) -> str:
        """The alternative it holds, as the brackets spelled it - or ``""`` held nothing."""
        return self._kind

    #: ``std::variant::npos``: the index a variant that holds no alternative answers.
    valueless_index: ClassVar[int] = -1

    def index(self) -> int:
        """``index()``: which alternative it holds, counting from zero.

        A variant a throwing copy left holding nothing answers ``variant_npos``, which
        C++ spells as a ``size_t``'s largest value and is minus one here.
        """
        if self._kind is None:
            return self.valueless_index
        return self.alternatives.index(self._kind)

    def valueless_by_exception(self) -> bool:
        """``valueless_by_exception()``: whether it holds no alternative because a copy threw."""
        return self._kind is None

    def holds(self, kind: str) -> bool:
        """Is ``kind`` the alternative this one holds?"""
        if self._kind is None:
            return False
        return self._kind.replace("std::", "") == str(kind).replace("std::", "")

    def assigned(self, value: Any) -> Any:
        """``v = x``: the value copied in place, which is what C++'s ``operator=`` gives.

        The variant destroys the alternative it held and copy-constructs the new one, so a
        copy constructor that throws leaves it valueless - which is what a store through
        ``v = ThrowForVariant()`` reports of the variant afterwards. The copy is made
        here, where the store lands, rather than in the constructor the emitter builds for
        the value: C++ makes it in the same place, into a variant whose own alternative is
        already gone. A variant assigned into a variant of the *same* alternatives
        (``v = w``) is C++'s copy assignment, which keeps the alternative ``w`` holds; one
        of other alternatives is an alternative of this one - ``std::variant<int, float>``
        inside a ``std::variant<std::variant<int, float>, float>`` - and is copied in as
        that alternative.
        """
        return self._copied_in(*self._taken(value))

    def _copied_in(self, kind: str | None, held: Any) -> Any:
        """The alternative ``kind`` holding a copy of ``held`` - nothing, if the copy throws."""
        if kind is None:  # ``w`` held no alternative: the one assigned into holds none either
            self._kind, self._value = None, None
            return None
        try:
            copied = _copied(held)
        except Exception:
            self._kind, self._value = None, None
            raise
        self._kind, self._value = kind, copied
        return self._value

    def assigned_at(self, index: int, value: Any = None) -> Any:
        """``v.emplace<I>(x)``: the alternative the index names, whatever the value is.

        A file keeps a variant's tag, and two alternatives may be the same Python type -
        a ``float`` and a ``std::optional<int>``'s empty value are not told apart by the
        value - so the tag is what decides, not the value. ``valueless_index`` makes the
        variant hold nothing, as reading a valueless one back leaves it.
        """
        if index < 0:
            self._kind, self._value = None, None
        else:
            self._kind, self._value = self.alternatives[index], value
        return self._value

    #: The store ``assign_into`` drives, which the references' in-place rule looks for.
    _assign = assigned

    def __eq__(self, other: object) -> bool:
        """Two variants are equal when they hold the same alternative's same value."""
        if isinstance(other, variant):
            return bool(self._kind == other._kind and self._value == other._value)
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        equal = variant.__eq__(self, other)
        return True if not isinstance(equal, bool) else not equal

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        if self._kind is None:
            return f"<{type(self).__name__} valueless>"
        return f"<{type(self).__name__} {self._kind} {self._value!r}>"

    def __str__(self) -> str:
        """``*v`` as text: the held value, which a read as a string converts to."""
        return str(self.held)

    def __int__(self) -> int:
        """``*v`` as a number: the held value, converted as its kind converts."""
        return int(self.held)

    def __float__(self) -> float:
        """``*v`` as a float: the held value, converted as its kind converts."""
        return float(self.held)


#: The names a cell of the translation goes by, whose ``value`` is what it refers to.
_CELL_NAMES = ("Cell", "ItemRef", "AttrRef")


def _copied(value: Any) -> Any:
    """``T b = a;`` for a value a variant is assigned: a copy, as C++'s ``operator=`` makes.

    ``copy.deepcopy`` is what a class of the program's copy constructor answers to - a
    translated ``__deepcopy__`` raises where C++'s copy constructor does - so a throw here
    is the throw that leaves a variant valueless, and it is not swallowed.
    """
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    return copy.deepcopy(value)


def _through(held: Any) -> Any:
    """What a pointer or a reference to a value points at: a cell's value, or the object.

    ``std::get_if<T>(&v)`` - and ``std::get_if<T>(p)`` of a ``variant<Ts...>*`` - reach the
    variant through a pointer, which the translation keeps as a cell, the name's own, or as
    a library's value holder, which says so with ``_cint_cell``.
    """
    if isinstance(held, variant):
        return held
    if type(held).__name__ in _CELL_NAMES or getattr(held, "_cint_cell", False):
        return held.value
    return held


class _HoldsAlternative:
    """``std::holds_alternative<T>(v)``: ``std.holds_alternative['T'](v)``.

    The question still answers a plain Python value - which a store that rebound
    the name left - because a value knows its own kind.
    """

    def __getitem__(self, kind: str) -> Callable[..., bool]:
        def holds(held: Any) -> bool:
            if isinstance(held, variant):
                return held.holds(kind)
            return _holds_kind(str(kind), held)

        return holds


#: ``std::holds_alternative<T>``: the subscript names ``T``.
holds_alternative = _HoldsAlternative()


class _GetIf:
    """``std::get_if<T>(&v)``: ``std.get_if['T'](v)`` - the pointer C++ answers.

    A pointer to what the variant holds is the value wrapped for ``*q`` - and a
    variant holding another alternative, or nothing, answers null, as C++'s does.
    """

    def __getitem__(self, kind: str) -> Callable[..., Any]:
        def pointer(pointer_to: Any) -> Any:
            held = _through(pointer_to)
            if isinstance(held, variant):
                return [held.held] if held.holds(kind) else None
            return [held] if _holds_kind(str(kind), held) else None

        return pointer


#: ``std::get_if<T>``: the subscript names ``T``.
get_if = _GetIf()


class byte:
    """``std::byte``: a byte, the arithmetic C++ spells on one - or, and, shifted,
    complemented - the integer it holds, which ``to_integer`` reads."""

    __slots__ = ("_value",)

    def __init__(self, value: Any = 0) -> None:
        self._value = int(value) & 0xFF

    def __or__(self, other: Any) -> Any:
        return byte(self._value | int(other))

    def __and__(self, other: Any) -> Any:
        return byte(self._value & int(other))

    def __xor__(self, other: Any) -> Any:
        return byte(self._value ^ int(other))

    def __lshift__(self, other: Any) -> Any:
        return byte(self._value << int(other))

    def __rshift__(self, other: Any) -> Any:
        return byte(self._value >> int(other))

    def __invert__(self) -> Any:
        return byte(~self._value)

    def __ior__(self, other: Any) -> Any:
        self._value |= int(other)
        return self

    def __iand__(self, other: Any) -> Any:
        self._value &= int(other)
        return self

    def __ixor__(self, other: Any) -> Any:
        self._value ^= int(other)
        return self

    def __int__(self) -> int:
        return self._value

    def __index__(self) -> int:
        return self._value

    def __eq__(self, other: object) -> bool:
        return self._value == int(other)

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash(self._value)

    def __repr__(self) -> str:
        return f"<std::byte {self._value}>"


class _ToInteger:
    """``std::to_integer<T>(b)``: the integer a byte holds, in the type asked."""

    def __getitem__(self, kind: Any) -> Any:
        def read(given: Any) -> int:
            return int(given)

        return read

    def __call__(self, given: Any) -> int:
        return int(given)

    def __repr__(self) -> str:
        return "<std.to_integer template>"


#: ``std::to_integer<T>``: the subscript names the type; the call reads the byte.
to_integer = _ToInteger()


def labs(value: Any) -> Any:
    """``std::labs``: the absolute value of a ``long``, which ``abs`` already gives."""
    return abs(value)


def llabs(value: Any) -> Any:
    """``std::llabs``: the absolute value of a ``long long``, which ``abs`` gives."""
    return abs(value)


class div_t:
    """``std::div_t``: a division's quotient and remainder - C's truncating kind, not
    Python's flooring one."""

    __slots__ = ("quot", "rem")

    def __init__(self, quot: Any, rem: Any) -> None:
        self.quot = quot
        self.rem = rem

    def __repr__(self) -> str:
        return f"<std::div_t {self.quot}r{self.rem}>"


def div(numerator: Any, denominator: Any) -> div_t:
    """``std::div(n, d)``: the quotient and the remainder, truncated toward zero as C
    divides - ``div(-7, 2)`` is ``-3`` remainder ``-1``, not Python's floor."""
    quot = int(numerator / denominator)
    return div_t(quot, numerator - quot * denominator)


#: ``std::ldiv_t``/``std::lldiv_t``: the same pair, of the longer integers.
ldiv_t = div_t
lldiv_t = div_t


def ldiv(numerator: Any, denominator: Any) -> div_t:
    """``std::ldiv``: ``div`` of two ``long``s, the same truncated pair."""
    return div(numerator, denominator)


def lldiv(numerator: Any, denominator: Any) -> div_t:
    """``std::lldiv``: ``div`` of two ``long long``s, the same truncated pair."""
    return div(numerator, denominator)


class _Forward:
    """``std::forward<T>(x)``: the value handed on, whichever of its categories it is.

    The translated call is subscripted - ``forward['int'](x)`` - and the host's own
    plain spelling stays callable, which this keeps both of.
    """

    def __getitem__(self, kind: Any) -> Callable[..., Any]:
        def forwarded(value: Any) -> Any:
            return value

        return forwarded

    def __call__(self, value: Any) -> Any:
        return value

    def __repr__(self) -> str:
        return "<std.forward template>"


#: ``std::forward<T>``: the subscript names ``T``; the call hands the value on.
forward = _Forward()


class function:
    """``std::function<S>``: the callable it holds, called through as it is.

    The subscript names the signature; nothing of it is observable at runtime, so
    any callable is held and called - which is what a translation hands it.
    """

    __slots__ = ("_held",)

    def __class_getitem__(cls, kind: Any) -> type:
        """``function['int(int)']``: the class, whatever the signature says."""
        return cls

    def __init__(self, *values: Any) -> None:
        self._held: Any = values[0] if values else None

    def __call__(self, *args: Any) -> Any:
        """The call of the callable it holds."""
        return self._held(*args)

    def __repr__(self) -> str:
        return f"<std::function {self._held!r}>"


#: ``std::underlying_type_t<T>``: the integer a scoped enumeration is held as, which is ``int``.
underlying_type_t = int


class _Namespace:
    """A standard namespace whose members a macro names: ``std::experimental``."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"std::{self.name}"

    def __getattr__(self, member: str) -> Any:
        raise AttributeError(f"std::{self.name} has no member {member!r} here")


#: ``std::experimental``: the namespace a header a macro includes puts ``simd`` in; what a
#: ROOT macro does with a member of it is name it, and no translated macro calls one.
experimental = _Namespace("experimental")
#: ``std::chrono_literals``: what ``using namespace`` brings in the ``1s``/``500ms`` suffixes.
chrono_literals = _Namespace("chrono_literals")
