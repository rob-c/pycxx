"""``std::mt19937`` and the distributions a macro draws from it, number for number as libc++'s.

ROOT's interpreter on macOS is built against libc++, so a macro's random
numbers are libc++'s: the Mersenne Twister of the standard (seeded 5489
unless told), ``generate_canonical`` of two of its words for a double and of
one for a float, ``uniform_real_distribution`` scaling that,
``normal_distribution`` by Marsaglia's polar method, keeping the second of each
pair for the next call, ``poisson_distribution`` as libc++ draws its counts, and
``bernoulli_distribution`` the canonical draw compared with its probability.
Where libc++ writes ``a * b + c`` clang fuses it on arm64, the Mac ROOT's runs are
compared on, so those steps are rounded once here too wherever the machine fuses
(:func:`fmuladd`).
"""

from __future__ import annotations

import math
import os as os
import sys as sys
from collections.abc import Callable as Callable
from typing import Any as Any

import numpy as np

from .contraction import fmuladd as fmuladd
from .contraction import fmuladdf as fmuladdf

__all__ = ["bernoulli_distribution", "default_random_engine", "mt19937", "normal_distribution",
           "random_device", "uniform_real_distribution", "uniform_int_distribution",
           "exponential_distribution", "poisson_distribution"]  # fmt: skip

#: The twister's word count, its shift, and the constants of its recurrence and tempering.
N, M = 624, 397
MATRIX_A, UPPER, LOWER = 0x9908B0DF, 0x80000000, 0x7FFFFFFF
DEFAULT_SEED = 5489


class mt19937:
    """``std::mt19937``: 32-bit words from the standard Mersenne Twister."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed(seed)

    def seed(self, value: int = DEFAULT_SEED) -> None:
        state = [int(value) & 0xFFFFFFFF]
        for i in range(1, N):
            previous = state[-1]
            state.append((1812433253 * (previous ^ (previous >> 30)) + i) & 0xFFFFFFFF)
        self._state = np.array(state, dtype=np.uint64)
        self._words: list[int] = []

    def _twist(self) -> None:
        """The next 624 words, the recurrence worked in the runs whose inputs are known."""
        mt = self._state
        for start, stop in ((0, N - M), (N - M, 2 * (N - M)), (2 * (N - M), N)):
            i = np.arange(start, stop)
            y = (mt[i] & UPPER) | (mt[(i + 1) % N] & LOWER)
            mt[i] = mt[(i + M) % N] ^ (y >> 1) ^ ((y & 1) * MATRIX_A)
        self._words = _tempered(mt)


    def __call__(self) -> int:
        if not self._words:
            self._twist()
        return self._words.pop()

    def discard(self, count: int) -> None:
        for _ in range(int(count)):
            self()

    @staticmethod
    def min() -> int:
        return 0

    @staticmethod
    def max() -> int:
        return 0xFFFFFFFF


class default_random_engine:
    """``std::default_random_engine``: libc++'s ``minstd_rand``, the 31-bit LCG of
    ``48271 * x mod (2**31 - 1)``, seeded 1. `std::shuffle` and the distributions
    take one where a macro names no engine of its own."""

    MODULUS = 2147483647
    MULTIPLIER = 48271

    def __init__(self, seed: int = 1) -> None:
        self.seed(seed)

    def seed(self, value: int = 1) -> None:
        self._state = int(value) % self.MODULUS

    def __call__(self) -> int:
        self._state = (self.MULTIPLIER * self._state) % self.MODULUS
        return self._state

    def discard(self, count: int) -> None:
        for _ in range(int(count)):
            self()

    @staticmethod
    def min() -> int:
        return 1

    @staticmethod
    def max() -> int:
        return default_random_engine.MODULUS - 1


def _tempered(state: np.ndarray[Any, Any]) -> list[int]:
    """The words a twisted state gives, in the order they are drawn (last first, for ``pop``)."""
    y = state.copy()
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return list((y & 0xFFFFFFFF).tolist()[::-1])


def _span(engine: Any) -> float:
    """The engine's width as libc++'s ``generate_canonical`` measures it, not ``2**32``."""
    return float(engine.max() - engine.min() + 1)


def canonical(engine: Any) -> float:
    """libc++'s ``generate_canonical<double, 53>``: two words over the engine's own span."""
    span = _span(engine)
    low = float(engine() - engine.min())
    return (low + float(engine() - engine.min()) * span) / (span * span)


def canonical_float(engine: Any) -> np.float32:
    """libc++'s ``generate_canonical<float, 24>``: one word over the engine's span, in float
    arithmetic, so that a word near the top rounds to 1.0, as libc++'s does."""
    return np.float32(engine() - engine.min()) / np.float32(_span(engine))


class uniform_real_distribution:
    """``std::uniform_real_distribution(a, b)``: of ``double``, or of ``float`` when named so,
    whose values are worked out in float arithmetic from one word each."""

    def __init__(self, a: float = 0.0, b: float = 1.0) -> None:
        self._a, self._b = float(a), float(b)

    def __class_getitem__(cls, kind: Any) -> type:
        return _FloatUniform if str(kind).strip() == "float" else cls

    def __call__(self, engine: Any) -> float:
        return fmuladd(self._b - self._a, canonical(engine), self._a)

    def a(self) -> float:
        return self._a

    def b(self) -> float:
        return self._b

    def reset(self) -> None:
        """``reset``: nothing is kept between calls."""


class _FloatUniform(uniform_real_distribution):
    """``std::uniform_real_distribution<float>``: ``(b - a) * u + a`` in floats, the multiply
    and the add fused, as clang contracts them on the arm64 Mac ROOT's runs are compared on."""

    def __init__(self, a: float = 0.0, b: float = 1.0) -> None:
        super().__init__(float(np.float32(a)), float(np.float32(b)))
        self._width = float(np.float32(self._b) - np.float32(self._a))

    def __call__(self, engine: Any) -> float:
        return fmuladdf(self._width, float(canonical_float(engine)), self._a)


class uniform_int_distribution:
    """``std::uniform_int_distribution<T>(a, b)``: each integer of ``[a, b]`` alike likely.

    libc++ masks as many of an engine word's low bits as the interval needs and rejects the
    words the interval cannot hold, so a stream of draws is the same as C++'s for the same
    engine and seed - one word per ``w`` bits, ``w`` being the bits ``b - a + 1`` takes. The
    rejection is what keeps the answers even: an interval of ten out of sixteen cannot be
    scaled, only refused.
    """

    def __init__(self, a: int = 0, b: int | None = None) -> None:
        low = int(a)
        high = self._widest if b is None else int(b)
        self._a, self._b = min(low, high), max(low, high)
        #: The engine this interval last drew from, and what a draw from it is: one masked
        #: word of the engine (a call of nothing, because it closes over the engine), or the
        #: :class:`_IndependentBits` engine stepping through a draw of several. What decides
        #: that is the interval and the engine's span, and a fill loop makes millions of
        #: draws from one distribution: keeping it took a draw from 2.1 us to 0.8 us, and
        #: writing the whole draw as one call took it to 0.2 us.
        self._draws: tuple[Any, Callable[[], int] | None, _IndependentBits | None] | None = None

    #: The interval's other end when a macro names only one - C++'s ``b`` defaulting to the
    #: widest value of the ``T`` the class was subscripted with, which ``atomic<int>``'s
    #: ``(0, 2147483647)`` and ``atomic<unsigned int>``'s ``(0, 4294967295)`` are.
    _widest = 2147483647

    def __class_getitem__(cls, kind: Any) -> type:
        return _spanned(kind)

    def __call__(self, engine: Any) -> int:
        held = self._draws
        if held is not None and held[0] is engine:
            word = held[1]
            if word is not None:
                return word()
            draws = held[2]
            width = self._b - self._a + 1
            while True:
                drawn = draws()
                if drawn < width:
                    return self._a + drawn
        return self._cold(engine)

    def _cold(self, engine: Any) -> int:
        """The first draw from an engine: the one that works out what the later draws are.

        Its shapes are kept beside the engine, so this runs once per engine a distribution is
        handed - and an interval too wide for the engine is refused here, every time, because
        nothing is kept of a draw that could not be made.
        """
        self._draws = self._shapes(engine)
        return self(engine)

    def _shapes(self, engine: Any) -> tuple[Any, Callable[[], int] | None, _IndependentBits | None]:
        """What a draw from this engine is: one masked word, or the bits engine of several.

        C++ makes a draw in three steps - the words it takes, the bits each contributes, and
        the rejection that keeps the answers even - and almost every draw in a program is one
        word of an interval no word is refused for. That one is the engine's own word, masked
        and added, and it is written as that arithmetic; only a draw of several words, or one
        where a word can be refused, keeps the :class:`_IndependentBits` engine.
        """
        width = self._b - self._a + 1
        if width == 1:  # libc++ answers the one value without drawing at all
            return (engine, _constant(self._a), None)
        bits = self._independent(engine, width)
        return (engine, bits.single_word(self._a, width), bits)

    def _independent(self, engine: Any, width: int) -> _IndependentBits:
        """The independent-bits engine this interval draws through, made once per engine.

        Its arithmetic - how many words a draw takes, and where each one's bits go - is the
        interval's and the engine's span's, and a fill loop makes millions of draws from one
        distribution, so it is made on the first draw from an engine and kept. C++ refuses an
        interval its engine cannot hold; that check is made here, once, with the making.
        """
        if width > int(engine.max()) - int(engine.min()) + 1:
            raise ValueError(f"uniform_int_distribution({self._a}, {self._b}) is wider than "
                             "the engine it draws from")
        return _IndependentBits(engine, (width - 1).bit_length())

    def a(self) -> int:
        return self._a

    def b(self) -> int:
        return self._b

    def min(self) -> int:
        return self._a

    def max(self) -> int:
        return self._b

    def reset(self) -> None:
        """``reset``: nothing is kept between calls."""


class _IndependentBits:
    """libc++'s ``__independent_bits_engine``: ``w`` bits of the engine's words, a draw.

    A word holds more bits than an interval needs, so the low ``w`` of them are masked off
    - and the words whose masked value the interval cannot hold are drawn again, which is
    what makes every answer equally likely. ``w`` bits take more than one word only when
    ``w`` is wider than a word's share, so a narrow interval is one word a draw.
    """

    def __init__(self, engine: Any, wanted: int) -> None:
        self._engine = engine
        self._low = int(engine.min())
        span = int(engine.max()) - self._low + 1
        if span > 0x100000000:  # a 64-bit engine's whole span is not masked here
            raise ValueError(f"a {type(engine).__name__}'s whole span is wider than this "
                             "runtime's independent-bits engine keeps")
        self._span = span
        #: libc++'s ``__m``: the shift at which the span's own bits run out.
        share = max(span.bit_length() - 1, 1)
        self._words = wanted // share + (1 if wanted % share else 0)
        self._w0 = wanted // self._words
        kept = _multiple(self._span, self._w0)
        if span - kept > kept // self._words:  # one word fewer would waste too many draws
            self._words += 1
            self._w0 = wanted // self._words
            kept = _multiple(self._span, self._w0)
        self._kept = kept
        self._narrow = self._words - wanted % self._words
        self._kept_wide = _multiple(self._span, self._w0 + 1)
        self._mask0 = (1 << self._w0) - 1
        self._mask1 = (1 << (self._w0 + 1)) - 1

    def __call__(self) -> int:
        drawn = 0
        for _ in range(self._narrow):
            drawn = _stacked(drawn, self._w0, self._some(self._kept, self._mask0))
        for _ in range(self._words - self._narrow):
            drawn = _stacked(drawn, self._w0 + 1, self._some(self._kept_wide, self._mask1))
        return drawn

    def single_word(self, base: int, width: int) -> Callable[[], int] | None:
        """The whole draw as one masked word, or ``None`` when it is not one word.

        A draw is one word of the engine's, with nothing in it ever refused twice, when its
        ``w`` bits fit in one word, the engine's span is a whole number of ``2**w`` blocks,
        and ``width`` is exactly the ``2**w`` those bits hold - so no masked value is ever
        past the interval. A ``uint32_t`` interval over a 32-bit engine is that case, and so
        is every interval of a power of two: libc++'s answer is then that word's low ``w``
        bits plus the interval's start, and the whole draw is arithmetic on one call of the
        engine - the shape a fill loop makes millions of.
        """
        if self._words != 1 or self._narrow != 1 or self._kept != self._span:
            return None
        if self._mask0 != width - 1:
            return None
        engine, low, mask = self._engine, self._low, self._mask0
        if base == 0 and low == 0 and mask == 0xFFFFFFFF:
            return engine.__call__  # every bit of the word is the draw, start to finish
        if base == 0:
            return lambda: (int(engine()) - low) & mask
        return lambda: base + ((int(engine()) - low) & mask)

    def _some(self, kept: int, mask: int) -> int:
        """A word's low bits, drawn again until the value is one ``kept`` holds."""
        while True:
            word = int(self._engine()) - self._low
            if word < kept:
                return word & mask


def _multiple(span: int, bits: int) -> int:
    """``(span >> bits) << bits``: the largest multiple of ``2**bits`` the span holds."""
    return 0 if bits >= 64 else (span >> bits) << bits


def _constant(value: int) -> Callable[[], int]:
    """A draw that is the one value: an interval of one takes no word of the engine's."""
    return lambda: value


def _spanned(kind: Any) -> type:
    """``std::uniform_int_distribution<T>``: the class whose other end is ``T``'s own.

    C++ declares ``uniform_int_distribution<T>(a = 0, b = numeric_limits<T>::max())``, so
    ``std::uniform_int_distribution<std::uint32_t> distrib;`` draws over the whole of a
    twenty-bit unsigned word rather than over one value, and one given a range is the same
    class with that range. The type arrives as a C++ spelling or as a NumPy one, each of
    which :data:`~pycxx.ctype.INTEGRAL` has a width for.
    """
    from ..ctype import INTEGRAL, STD_TYPEDEFS  # ctype imports the dialect, which is no
    #                                             # import of the standard library's own

    spelled = _spelling(kind)
    widened = STD_TYPEDEFS.get(spelled, spelled)
    bits = INTEGRAL.get(widened)
    if bits is None:
        raise TypeError(f"std::uniform_int_distribution<{spelled}> needs an integer type: "
                        f"{spelled} has no width to draw over")
    widest = 2**bits - 1 if widened.startswith("unsigned") else 2 ** (bits - 1) - 1
    name = f"uniform_int_distribution<{spelled}>"
    if name not in _SPANNED:
        members = {"_widest": widest, "__cpp_name__": name, "__slots__": ()}
        _SPANNED[name] = type(name, (uniform_int_distribution,), members)
    return _SPANNED[name]


def _spelling(kind: Any) -> str:
    """A template argument's C++ name, whether it came as a name or as a NumPy type."""
    if isinstance(kind, str):
        return kind
    if isinstance(kind, type) and issubclass(kind, np.generic):
        return NUMPY_SPELLINGS.get(np.dtype(kind).name, np.dtype(kind).name)
    return NUMPY_SPELLINGS.get(getattr(kind, "name", str(kind)), str(kind))


#: The C++ spelling of each NumPy scalar type, for a subscript written with one.
NUMPY_SPELLINGS = {"uint32": "uint32_t", "int32": "int32_t", "uint64": "uint64_t",
                   "int64": "int64_t", "uint16": "uint16_t", "int16": "int16_t",
                   "uint8": "uint8_t", "int8": "int8_t"}  # fmt: skip

#: The classes a subscript of :class:`uniform_int_distribution` has made so far.
_SPANNED: dict[str, type] = {}


def _stacked(drawn: int, bits: int, word: int) -> int:
    """``word`` after ``drawn``'s ``bits`` - a value that has taken a whole word starts over."""
    if bits >= 32:
        return word
    return ((drawn << bits) + word) & 0xFFFFFFFF


class normal_distribution:
    """``std::normal_distribution(mean, stddev)``: Marsaglia's polar method, a pair at a time."""

    def __init__(self, mean: float = 0.0, stddev: float = 1.0) -> None:
        self._mean, self._stddev = float(mean), float(stddev)
        self._kept: float | None = None

    def __class_getitem__(cls, kind: Any) -> type:
        return cls

    def __call__(self, engine: Any) -> float:
        if self._kept is not None:
            up, self._kept = self._kept, None
        else:
            up = self._pair(engine)
        return fmuladd(up, self._stddev, self._mean)

    def _pair(self, engine: Any) -> float:
        while True:
            u = 2.0 * canonical(engine) - 1.0
            v = 2.0 * canonical(engine) - 1.0
            s = fmuladd(u, u, v * v)
            if 0.0 < s <= 1.0:
                break
        factor = math.sqrt(-2.0 * math.log(s) / s)
        self._kept = v * factor
        return u * factor

    def mean(self) -> float:
        return self._mean

    def stddev(self) -> float:
        return self._stddev

    def reset(self) -> None:
        self._kept = None


class bernoulli_distribution:
    """``std::bernoulli_distribution(p)``: ``true`` with probability ``p``.

    libc++ draws one ``uniform_real_distribution<double>`` of the default ``[0, 1)`` and
    answers whether it is below ``p``, so this is the same draw of the same engine - which
    is what a test that swaps two views according to the coin needs, since the same seed
    must leave the same words for whatever draws next.
    """

    def __init__(self, probability: float = 0.5) -> None:
        self._p = float(probability)

    def __class_getitem__(cls, kind: Any) -> type:
        return cls

    def __call__(self, engine: Any) -> bool:
        return canonical(engine) < self._p

    def p(self) -> float:
        return self._p

    def min(self) -> bool:
        return False

    def max(self) -> bool:
        return True

    def reset(self) -> None:
        """``reset``: nothing is kept between calls."""


class exponential_distribution:
    """``std::exponential_distribution(lambda)``: ``-log(1 - u) / lambda``, one double ``u``."""

    def __init__(self, rate: float = 1.0) -> None:
        self._lambda = float(rate)

    def __class_getitem__(cls, kind: Any) -> type:
        return cls

    def __call__(self, engine: Any) -> float:
        return -math.log(1.0 - canonical(engine)) / self._lambda

    def reset(self) -> None:
        """``reset``: nothing is kept between calls."""


#: ``n!`` for the counts below ten, which libc++'s Poisson weighs a small count with.
FACTORIALS = (1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880)

#: The coefficients of libc++'s series for ``log(1 + v)``-like terms of a large count's weight.
POISSON_SERIES = (0.1250060, -0.1384794, 0.1421878, -0.1661269, 0.2000118, -0.2500068,
                  0.3333333, -0.5)  # fmt: skip


class poisson_distribution:
    """``std::poisson_distribution(mean)``, count for count as libc++'s.

    Below a mean of ten a count is how many uniform numbers multiply to more than
    ``exp(-mean)``; from ten on it is Ahrens and Dieter's normal approximation with its
    exponential correction, step for step as libc++ writes it, so that the same engine
    gives the same counts and leaves the same words for whatever draws next.
    """

    def __init__(self, mean: float = 1.0) -> None:
        self._mean = sys.float_info.max if math.isinf(mean) else float(mean)
        if self._mean < 10:
            self._l = math.exp(-self._mean)
            return
        mean = self._mean
        self._s = math.sqrt(mean)
        self._d = 6 * mean * mean
        self._l = float(math.trunc(mean - 1.1484))
        self._omega = 0.3989423 / self._s
        b1 = 0.4166667e-1 / mean
        b2 = 0.3 * b1 * b1
        c3 = 0.1428571 * b1 * b2
        c2 = fmuladd(-15.0, c3, b2)
        c1 = fmuladd(45.0, c3, fmuladd(-6.0, b2, b1))
        self._c = (fmuladd(-15.0, c3, fmuladd(3.0, b2, 1.0 - b1)), c1, c2, c3)
        self._c_tail = 0.1069 / mean

    def __class_getitem__(cls, kind: Any) -> type:
        return cls

    def __call__(self, engine: Any) -> int:
        return self._small(engine) if self._mean < 10 else self._large(engine)

    def _small(self, engine: Any) -> int:
        count, p = 0, canonical(engine)
        while p > self._l:
            p *= canonical(engine)
            count += 1
        return count

    def _large(self, engine: Any) -> int:
        """A count near the mean: the normal guess kept when it passes the quick test,
        else the exponential's draws until one is accepted."""
        g = fmuladd(self._s, normal_distribution()(engine), self._mean)
        if g > 0:
            tx = float(math.trunc(g))
            if tx >= self._l:
                return _clamped(tx)
            difmuk, u = self._mean - tx, canonical(engine)
            if self._d * u >= difmuk * difmuk * difmuk:
                return _clamped(tx)
            if self._accepts(tx, difmuk, u, None):
                return _clamped(tx)
        return self._from_exponential(engine)

    def _from_exponential(self, engine: Any) -> int:
        draw = exponential_distribution()
        while True:
            e = draw(engine)
            u = canonical(engine)
            u += u - 1.0
            t = 1.8 + (-e if u < 0 else e)
            if t <= -0.6744:
                continue
            tx = float(math.trunc(fmuladd(self._s, t, self._mean)))
            if self._accepts(tx, self._mean - tx, u, e):
                return _clamped(tx)

    def _accepts(self, tx: float, difmuk: float, u: float, e: float | None) -> bool:
        """Whether the count ``tx`` is kept: its weight against the normal's, with the
        exponential's ``e`` when the count came from it."""
        px, py = self._weight(tx, difmuk)
        r = (0.5 - difmuk) / self._s
        r2 = r * r
        fx = -0.5 * r2
        c0, c1, c2, c3 = self._c
        fy = self._omega * fmuladd(fmuladd(fmuladd(c3, r2, c2), r2, c1), r2, c0)
        if e is None:
            return fmuladd(-u, fy, fy) <= py * math.exp(px - fx)
        return self._c_tail * abs(u) <= fmuladd(py, math.exp(px + e), -(fy * math.exp(fx + e)))

    def _weight(self, tx: float, difmuk: float) -> tuple[float, float]:
        """The logarithm's part and the factor of a count's Poisson weight, as libc++ splits it."""
        if 0 <= tx < 10:
            return -self._mean, math.pow(self._mean, tx) / FACTORIALS[int(tx)]
        delta = 0.8333333e-1 / tx
        delta = fmuladd(-(4.8 * delta * delta), delta, delta)
        v = difmuk / tx
        if abs(v) > 0.25:
            px = fmuladd(tx, math.log(1 + v), -difmuk) - delta
        else:
            series = POISSON_SERIES[0]
            for coefficient in POISSON_SERIES[1:]:
                series = fmuladd(series, v, coefficient)
            px = fmuladd(tx * v * v, series, -delta)
        return px, 0.3989423 / math.sqrt(tx)

    def mean(self) -> float:
        return self._mean

    def reset(self) -> None:
        """``reset``: nothing is kept between calls."""


def _clamped(count: float) -> int:
    """A count as libc++'s ``__clamp_to_integral`` makes an ``int`` of it: cut at its range."""
    return int(max(-(2**31), min(count, 2**31 - 1)))


class random_device:
    """``std::random_device``: the standard's source of numbers nothing seeds.

    A macro draws a seed from it - ``std::default_random_engine eng(seed())`` - so what the
    numbers are cannot be compared with anything; the standard promises only that each is
    in ``[min(), max()]``, that two devices need not agree, and that ``entropy()`` says
    whether this one leaves a macro's stream to chance.  The system's own entropy is
    where the draws come from, as libc++'s are, so a program that seeds from one behaves
    as ROOT's does: each run starts somewhere else.
    """

    #: ``mt19937``'s own span, which a ``default_random_engine`` narrows: a seed drawn here
    #: is reduced modulo the engine's modulus when it is given to one, as C++ reduces it.
    _BITS = 32

    def __init__(self, token: Any = "") -> None:
        #: The token a macro may name - ``"/dev/urandom"`` - which a stand-in cannot honour
        #: and does not need to: the system's entropy is the same stream.
        self.token = str(token)

    def __call__(self) -> int:
        return int.from_bytes(os.urandom(self._BITS // 8), "little")

    def entropy(self) -> float:
        """How much of the draw is left to chance - all of it, the system's source being
        yet another of the standard's allowed answers."""
        return float(self._BITS)

    @staticmethod
    def min() -> int:
        return 0

    @staticmethod
    def max() -> int:
        return 2**32 - 1
