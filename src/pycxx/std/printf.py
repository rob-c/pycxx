"""``printf`` and its family, printing exactly what C's would.

Python's ``%`` formatting is C's, nearly: the flags, widths, precisions and
``%d %e %f %g %x %o %s %c`` agree character for character, ``%g`` included.
What differs is handled here: the length modifiers (``%ld``, ``%lld``,
``%hd``, ``%zu``) are dropped after they have said how wide the argument is,
``%u``, ``%x`` and ``%o`` show a negative number as C does - its two's
complement at that width - ``%s`` of a null pointer is ``(null)``, and the
thousands flag ``'`` is ignored as the C locale does. POSIX's ``n$`` names the
argument a conversion takes, so ``%2$s %1$s`` prints the two the other way round.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable as Callable
from fractions import Fraction
from typing import Any as Any

from .cells import address_of as address_of
from .cstdio import standard as standard
from .turns import STDOUT

__all__ = ['cformat', 'printf', 'sprintf', 'fprintf', 'puts', 'putchar']

#: One conversion specification, with POSIX's ``n$`` before the flags naming which argument it
#: takes - ``%3$i`` is the third argument as an integer, whatever the conversions before it took.
SPEC = re.compile(
    r"%(?P<at>\d+\$)?(?P<flags>[-+ #0']*)(?P<width>\*|\d+)?(?:\.(?P<prec>\*|\d*))?"
    r"(?P<length>hh|h|ll|l|L|q|j|z|t|I64|I32)?(?P<conv>[diouxXeEfFgGaAcspn%])"
)

#: How many bits an integer argument has, by its length modifier.
BITS = {
    "hh": 8,
    "h": 16,
    None: 32,
    "l": 64,
    "ll": 64,
    "q": 64,
    "j": 64,
    "z": 64,
    "t": 64,
    "L": 64,
    "I64": 64,
    "I32": 32,
}


def _signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _integer(value: Any) -> int:
    if isinstance(value, str):
        return ord(value[:1] or "\0")
    return int(value)


class _Arguments:
    def __init__(self, fmt: str, args: tuple[Any, ...]) -> None:
        self.fmt = fmt
        self.args = args
        self.at = 0

    def next(self, at: str | None = None) -> Any:
        """The next argument not yet taken, or - where the conversion numbers its own with POSIX
        ``n$`` - the nth, counting from one, which takes nothing away from the others."""
        if at is not None:
            place = int(at.rstrip("$"))
            if not 1 <= place <= len(self.args):
                raise TypeError(
                    f"the format {self.fmt!r} wants argument {place}, and it was given "
                    f"{len(self.args)}"
                )
            return self.args[place - 1]
        if self.at >= len(self.args):
            raise TypeError(
                f"the format {self.fmt!r} wants more than the {len(self.args)} "
                f"argument{'s' if len(self.args) != 1 else ''} it was given"
            )
        value = self.args[self.at]
        self.at += 1
        return value


def _decimal(value: Any, length: str | None) -> int:
    number = _integer(value)
    return _signed(number, BITS[length]) if length in ("hh", "h") else number


def _unsigned(value: Any, length: str | None) -> int:
    return _integer(value) & ((1 << BITS[length]) - 1)


def _character(value: Any, length: str | None) -> str:
    return value[:1] if isinstance(value, str) else chr(_integer(value) & 0xFF)


def _pointer(value: Any, length: str | None) -> int:
    """``%p``: an object's address - remembered, so a line of C++ printed with it can name
    the object again - or a number that already is one."""
    if isinstance(value, int):
        return value
    return address_of(value)


def _text(value: Any, length: str | None) -> str:
    return "(null)" if value is None else str(value)


#: What each conversion makes of its argument before Python's ``%`` formats it.
CONVERTERS: dict[str, Callable[[Any, str | None], Any]] = {
    **dict.fromkeys("di", _decimal),
    **dict.fromkeys("ouxX", _unsigned),
    **dict.fromkeys("eEfFgGaA", lambda value, length: float(value)),
    "c": _character,
    "p": _pointer,
    "s": _text,
}


def _value(conv: str, length: str | None, value: Any) -> Any:
    return CONVERTERS[conv](value, length)


def _spec(found: re.Match[str], arguments: _Arguments) -> str:
    """The Python ``%`` specification for a C one: flags, width and precision, ``*`` read."""
    width = found["width"]
    if width == "*":
        width = str(int(arguments.next()))
    prec = found["prec"]
    if prec == "*":
        prec = str(int(arguments.next()))
    flags = found["flags"].replace("'", "")
    if width and width.startswith("-"):
        flags, width = flags + "-", width[1:]
    return "%" + flags + (width or "") + ("" if prec is None else "." + (prec or "0"))


#: A Python ``%`` specification's parts.
PARTS = re.compile(r"%([-+ #0]*)(\d*)(?:\.(\d+))?")
#: The hexadecimal digits a double's fraction has.
HEX_DIGITS = 13


def _mantissa(value: float, digits: int | None) -> tuple[str, int]:
    """The fraction's hexadecimal digits - as many as asked for, rounded to the nearest, or as
    few as say it exactly - and the power of two, of a number written ``1.fraction``."""
    half, power = math.frexp(abs(value))
    whole = int(math.ldexp(half, 53))  # 1.fraction, as a whole number of its last bit
    kept = HEX_DIGITS if digits is None else min(digits, HEX_DIGITS)
    whole = round(Fraction(whole, 16 ** (HEX_DIGITS - kept)))
    if whole >= 2 * 16**kept:  # 1.fff rounded up to 2
        whole, power = whole // 2, power + 1
    text = f"{whole:x}"[1:] if value else "0" * kept
    text = text.rstrip("0") if digits is None else text.ljust(digits, "0")
    return text, power - 1 if value else 0


def hexadecimal(value: float, spec: str = "%") -> str:
    """``%a``: the number to the last bit, ``0x1.8p+0``, in what ``spec`` asks for."""
    found = PARTS.match(spec)
    assert found is not None
    flags, width, digits = found[1], int(found[2] or 0), found[3]
    if not math.isfinite(value):
        return str(("%" + flags.replace("0", "") + found[2] + "f") % value)
    sign = "-" if math.copysign(1.0, value) < 0 else "+" if "+" in flags else " " * (" " in flags)
    fraction, power = _mantissa(value, None if digits is None else int(digits))
    point = "." if fraction or "#" in flags else ""
    body = f"{int(value != 0)}{point}{fraction}p{power:+d}"
    if "0" in flags and "-" not in flags:
        body = body.rjust(width - len(sign) - 2, "0")
    text = f"{sign}0x{body}"
    return text.ljust(width) if "-" in flags else text.rjust(width)


def _conversion(found: re.Match[str], arguments: _Arguments) -> str:
    conv = found["conv"]
    if conv == "%":
        return "%"
    if conv == "n":
        raise ValueError("%n writes a count through a pointer, which printf here does not do")
    spec = _spec(found, arguments)
    value = _value(conv, found["length"], arguments.next(found["at"]))
    if conv == "p":
        return "0x" + (spec + "x") % value if value else "(nil)"
    if conv in "aA":
        text = hexadecimal(value, spec)
        return text.upper() if conv == "A" else text
    return str((spec + {"i": "d", "u": "d"}.get(conv, conv)) % value)


def cformat(fmt: Any, *args: Any) -> str:
    """What C's ``sprintf(buffer, fmt, args...)`` would leave in the buffer."""
    arguments = _Arguments(str(fmt), args)
    return str(SPEC.sub(lambda found: _conversion(found, arguments), str(fmt)))


def printf(fmt: Any, *args: Any) -> int:
    """C's ``printf``: the formatted text on standard output, and how many characters it was."""
    text = cformat(fmt, *args)
    STDOUT.write(sys.stdout, text)
    return len(text)


def fprintf(stream: Any, fmt: Any, *args: Any) -> int:
    """C's ``fprintf`` to ``stdout``/``stderr`` (or any object with a ``write``)."""
    text = cformat(fmt, *args)
    standard(stream).write(text)
    return len(text)


def puts(text: Any) -> int:
    STDOUT.write(sys.stdout, f"{text}\n")
    return 1


def putchar(char: Any) -> int:
    STDOUT.write(sys.stdout, chr(char) if isinstance(char, int) else str(char)[:1])
    return 1


def sprintf(fmt: Any, *args: Any) -> str:
    """The text ``sprintf`` writes; the translation assigns it to the buffer named."""
    return cformat(fmt, *args)
