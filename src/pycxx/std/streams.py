"""``std::cout << x`` in Python, printing what C++'s iostreams print.

``cout`` here is an object whose ``<<`` writes and hands itself back, so the
translated chain reads exactly as the C++ did. What it writes follows the
stream's format state as C++'s does: a floating value has six significant
digits by default (``%g``), ``std::fixed`` and ``std::scientific`` switch
to ``%f`` and ``%e``, ``std::setprecision`` sets the digits, ``std::setw``
pads only the next value, ``std::setfill``, ``std::left``/``right``,
``std::boolalpha`` and ``std::hex`` do what they say, and a ``bool`` is
``1`` or ``0`` until ``boolalpha``.
"""

from __future__ import annotations

import builtins
import sys
from typing import Any as Any
from typing import TextIO as TextIO

from .cells import address_of
from .cerrno import failed
from .printf import hexadecimal
from .turns import STDERR, STDOUT, Turns

__all__ = [
    "ostream",
    "ostringstream",
    "stringstream",
    "ofstream",
    "ios",
    "openmode",
    "cout",
    "cerr",
    "clog",
    "endl",
    "ends",
    "flush",
    "fixed",
    "scientific",
    "defaultfloat",
    "left",
    "right",
    "boolalpha",
    "noboolalpha",
    "uppercase",
    "nouppercase",
    "hex",
    "dec",
    "oct",
    "showpos",
    "noshowpos",
    "setw",
    "setprecision",
    "setfill",
    "Manipulator",
    "stream_formatter",
    "pointer_text",
    "ostream_iterator",
]

#: ``std::ios_base::fmtflags``, the numbers libc++ gives the flags on the reference
#: machine (its ``<ios>``), with the three masks the members' bits make.
FMTFLAGS = {
    "boolalpha": 0x0001, "dec": 0x0002, "fixed": 0x0004, "hex": 0x0008,
    "internal": 0x0010, "left": 0x0020, "oct": 0x0040, "right": 0x0080,
    "scientific": 0x0100, "showbase": 0x0200, "showpoint": 0x0400,
    "showpos": 0x0800, "skipws": 0x1000, "unitbuf": 0x2000, "uppercase": 0x4000,
    "adjustfield": 0x0020 | 0x0080 | 0x0010,
    "basefield": 0x0002 | 0x0040 | 0x0008,
    "floatfield": 0x0100 | 0x0004,
}

#: ``std::ios_base::iostate``: libc++'s four bits, of which a stream here keeps the fail one.
IOSTATE = {"badbit": 0x1, "eofbit": 0x2, "failbit": 0x4, "goodbit": 0x0}



#: What a class with no text of its own gives for one: ``object``'s, which is its ``repr``.
#: A C++ object without an ``operator<<`` cannot be streamed at all, so one that reaches a
#: stream is a pointer to it, which C++ writes as its address.
TEXTLESS: Any = object.__str__

#: The macro's own ``operator<<(ostream&, const T&)``, by the class ``T`` it writes.
FORMATTERS: dict[type, Any] = {}


def stream_formatter(kind: type, writer: Any) -> None:
    """Remember that ``os << t`` of a ``kind`` is ``writer(os, t)``, as the macro defines it."""
    FORMATTERS[kind] = writer


def pointer_text(value: Any) -> str:
    """A pointer to an object as ``os << p`` writes it: its address, or ``0`` for a null one.
    The translation calls it where the type says pointer, since what it holds is the object.

    The address is the one :func:`pycxx.std.cells.address_of` gives, which remembers the object
    under it: a program that writes an address out as text to have an interpreter cast it back
    - ``sstr << &reader``, then ``*(TTreeReader*)0x…`` in a line of C++ - names that object.
    """
    return f"0x{address_of(value):x}" if value is not None else "0"


def _formatter(value: Any) -> Any:
    """What writes ``value`` piece by piece: the macro's own ``operator<<`` for its class, else
    a library class's ``cxx_write(stream)``, whose numbers the stream's own state then formats."""
    for kind in type(value).__mro__:
        found = FORMATTERS.get(kind)
        if found is not None:
            return found
    if hasattr(type(value), "cxx_write"):
        return _written_by_itself
    return None


def _written_by_itself(stream: ostream, value: Any) -> None:
    value.cxx_write(stream)


class Manipulator:
    """``std::endl``, ``std::setw(8)`` and the rest: a change to a stream's format state."""

    def __init__(
        self, name: str, text: str = "", *, flushes: bool = False, **changes: Any
    ) -> None:
        self.name = name
        #: What it writes. It is written from here and not through the stream's state, which
        #: the threads writing to one stream share: one would take another's end of line.
        self.text = text
        self.flushes = flushes
        self.changes = changes

    def __repr__(self) -> str:
        return f"std::{self.name}"

    def apply(self, stream: ostream) -> None:
        for key, value in self.changes.items():
            setattr(stream, key, value)


endl = Manipulator("endl", "\n", flushes=True)
flush = Manipulator("flush", flushes=True)
fixed = Manipulator("fixed", floatfield="fixed")
scientific = Manipulator("scientific", floatfield="scientific")
defaultfloat = Manipulator("defaultfloat", floatfield=None)
left = Manipulator("left", adjust="left")
right = Manipulator("right", adjust="right")
boolalpha = Manipulator("boolalpha", alpha=True)
noboolalpha = Manipulator("noboolalpha", alpha=False)
hex = Manipulator("hex", base=16)
dec = Manipulator("dec", base=10)
oct = Manipulator("oct", base=8)
showpos = Manipulator("showpos", plus=True)
noshowpos = Manipulator("noshowpos", plus=False)
uppercase = Manipulator("uppercase", upper=True)
nouppercase = Manipulator("nouppercase", upper=False)


def setw(width: int) -> Manipulator:
    return Manipulator("setw", _width=int(width))


def setprecision(digits: int) -> Manipulator:
    return Manipulator("setprecision", digits=int(digits))


def setfill(char: Any) -> Manipulator:
    return Manipulator("setfill", fill=chr(char) if isinstance(char, int) else str(char))


def _dereferenced(value: Any) -> Any:
    """``*it`` of an STL iterator handed to a stream: what it points at."""
    deref = getattr(type(value), "__deref__", None)
    return value if deref is None else deref(value)


def _object_text(value: Any) -> str:
    """An object as a stream writes it: by its class's own ``operator<<``, its text - or, for
    one with neither, as the pointer to it that is all C++ could have streamed."""
    inline = getattr(value, "cxx_ostream", None)  # a class with an operator<< of its own
    if callable(inline):
        return str(inline())
    if type(value).__str__ is TEXTLESS:
        return f"0x{address_of(value):x}"
    return str(value)


#: The streams a program is given, by the Python stream each writes to.
STANDARD = {"stdout": "cout", "stderr": "cerr"}


class ostream:
    """A C++ output stream over a Python text file: ``<<`` writes, as C++ would format it."""

    def __init__(
        self, target: TextIO | None = None, name: str = "stdout", turns: Turns | None = None
    ) -> None:
        self._target = target
        self._name = name
        self.floatfield: str | None = None
        #: ``basefield`` and ``adjustfield`` as the bits C++'s fields hold - kept as bits,
        #: since a field with none of them set is a state of its own, the decimal one C++'s
        #: number writer falls back on, and not the ``dec`` a stream that never changed has.
        self._basemask = FMTFLAGS["dec"]
        self._adjustmask = FMTFLAGS["right"]
        self.alpha = False
        self.plus = False
        #: ``std::uppercase``: hexadecimal digits and the letters of a floating form
        #: written in capitals, as C++'s flag makes them.
        self.upper = False
        #: ``width()``'s state, kept under another name because ``width`` is the method
        #: C++ declares - ``cout.width(12)`` sets the next field's width.
        self._width = 0
        self.digits = 6
        self.fill = " "
        #: The turns threads take at its lines, for a stream they share without asking.
        self._turns = turns
        self._original: streambuf | None = None
        self._redirect: streambuf | None = None

    def rdbuf(self, replacement: streambuf | None = None) -> streambuf:
        """Swap only the destination, leaving formatting on the stream that owns it."""
        if self._original is None:
            self._original = streambuf(owner=self)
        previous = self._redirect or self._original
        if replacement is not None:
            self._redirect = None if replacement is self._original else replacement
        return previous

    @property
    def redirected(self) -> bool:
        return self._redirect is not None

    @property
    def target(self) -> Any:
        """Where it writes: for ``cout`` and ``cerr``, whatever ``sys.stdout``/``stderr`` is now."""
        if self._target is not None:
            return self._target
        return getattr(sys, self._name)

    def __repr__(self) -> str:
        return f"<std::{STANDARD.get(self._name, 'ostream')}>"

    @property
    def base(self) -> int:
        """The base numbers are written in: the one the basefield's exact bits spell, as
        C++'s number writer takes them - decimal, the general case, wherever they spell
        none, and so after an ``unsetf`` that emptied the field."""
        held = {FMTFLAGS["hex"]: 16, FMTFLAGS["oct"]: 8, FMTFLAGS["dec"]: 10}
        return held.get(self._basemask, 10)

    @base.setter
    def base(self, value: int) -> None:
        self._basemask = {16: FMTFLAGS["hex"], 8: FMTFLAGS["oct"], 10: FMTFLAGS["dec"]}[
            int(value)
        ]

    @property
    def adjust(self) -> str:
        """The adjustment a wide field pads with: the one the adjustfield's exact bits
        spell - right, the general case, wherever they spell none."""
        held = {FMTFLAGS["left"]: "left", FMTFLAGS["right"]: "right",
                FMTFLAGS["internal"]: "internal"}
        return held.get(self._adjustmask, "right")

    @adjust.setter
    def adjust(self, value: str) -> None:
        self._adjustmask = {"left": FMTFLAGS["left"], "right": FMTFLAGS["right"],
                            "internal": FMTFLAGS["internal"]}[str(value)]

    def __lshift__(self, value: Any) -> ostream:
        if isinstance(value, Manipulator):
            value.apply(self)
            if value.text:
                self.write(value.text)
            if value.flushes:
                self.flush()
            return self
        writer = _formatter(value)
        if writer is not None:
            writer(self, value)
            return self
        text = self.format(value)
        self.write(self.pad(text))
        return self

    def write(self, text: str) -> None:
        target = self._redirect or self.target
        if self._turns is None:
            target.write(text)
        else:
            self._turns.write(target, text)

    def pad(self, text: str) -> str:
        width, self._width = self._width, 0
        if len(text) >= width:
            return text
        filler = self.fill * (width - len(text))
        return text + filler if self.adjust == "left" else filler + text

    def format(self, value: Any) -> str:
        """``value`` as this stream, in its present state, would write it."""
        value = _dereferenced(value)
        if isinstance(value, bool):
            return self._boolean(value)
        if isinstance(value, str):
            return value
        if _is_integer(value):
            return self._integer(int(value))
        if _is_floating(value):
            return self._floating(float(value))
        if value is None:
            return "0"
        return _object_text(value)

    def _boolean(self, value: bool) -> str:
        # ``std::uppercase`` does not reach the words ``boolalpha`` writes, as the
        # reference machine's own library prints them: ``true`` stays lower case.
        if not self.alpha:
            return str(int(value))
        return "true" if value else "false"

    def _integer(self, value: int) -> str:
        if self.base == 16:
            held = value & 0xFFFFFFFF if value < 0 else value
            return f"{held:X}" if self.upper else f"{held:x}"
        if self.base == 8:
            # Octal's digits have no letters, so ``std::uppercase`` changes nothing.
            held = value & 0xFFFFFFFF if value < 0 else value
            return f"{held:o}"
        return f"+{value}" if self.plus and value >= 0 else str(value)

    def _floating(self, value: float) -> str:
        sign = "+" if self.plus else ""
        letter = "E" if self.upper else "e"
        if self.floatfield == "fixed":
            return f"%{sign}.{self.digits}f" % value
        if self.floatfield == "scientific":
            return f"%{sign}.{self.digits}{letter}" % value
        if self.floatfield == "hex":  # to the last bit, whatever the precision
            text = hexadecimal(value, f"%{sign}")
            return text.upper() if self.upper else text
        general = "G" if self.upper else "g"
        return f"%{sign}.{max(self.digits, 1)}{general}" % value

    # -- the member functions macros call ----------------------------------

    def precision(self, digits: int | None = None) -> int:
        old = self.digits
        if digits is not None:
            self.digits = int(digits)
        return old

    def width(self, columns: int | None = None) -> int:
        """``width(n)``: the next field is ``n`` wide, and the call answers the width that
        was in force - which the one field then uses up, as ``ios_base::width`` does."""
        old = self._width
        if columns is not None:
            self._width = int(columns)
        return old

    def setf(self, *flags: Any) -> int:
        """``setf(f)``: the flag on and the flags before, which C++ gives back.  ``setf(f,
        mask)`` clears the masked bits first and sets only ``f``'s own among them, which
        is how a field is changed as one - ``setf(hex, basefield)``.  A manipulator
        (``std::hex``) is applied as ``<<`` applies it.  A field keeps one value here:
        the flag a later call asked for is the one in force."""
        before = self.flags()
        if flags and isinstance(flags[0], Manipulator):
            for flag in flags:
                if isinstance(flag, Manipulator):
                    flag.apply(self)
            return before
        flag = int(flags[0]) if flags else 0
        mask = int(flags[1]) if len(flags) > 1 else 0
        bits = (before & ~mask) | (flag & mask) if mask else before | flag
        self._adopt(bits)
        return before

    def unsetf(self, *flags: Any) -> None:
        """``unsetf(mask)``: the masked bits off; a field with none of its bits left in the
        mask's wake stays as it was, as C++'s unsetf leaves no base behind."""
        if flags and isinstance(flags[0], Manipulator):
            mask = FMTFLAGS.get(flags[0].name, 0)
        else:
            mask = int(flags[0]) if flags else 0
        self._adopt(self.flags() & ~mask)

    def flags(self) -> int:
        """``flags()``: the format flags in force, as the bits ``ios_base`` spells them -
        the ones this stream reads: the base, the adjustment, ``boolalpha``, ``showpos``
        and the two float fields.  ``hexfloat``, which no bit stands for, is not among
        them, and neither are the flags the stream never reads."""
        bits = self._basemask | self._adjustmask
        if self.alpha:
            bits |= FMTFLAGS["boolalpha"]
        if self.plus:
            bits |= FMTFLAGS["showpos"]
        if self.upper:
            bits |= FMTFLAGS["uppercase"]
        if self.floatfield == "fixed":
            bits |= FMTFLAGS["fixed"]
        if self.floatfield == "scientific":
            bits |= FMTFLAGS["scientific"]
        return bits

    def _adopt(self, bits: int) -> None:
        """The format state from flag bits: each field keeps the bits itself spells and
        no more, which is how C++'s fields are - a field with several of its bits set, or
        none, is the general case C++'s writers fall back on, decimal and right.

        ``setf(hex)`` with no mask therefore leaves a decimal stream decimal: ``dec``
        stays set beside the new ``hex``, and C++'s number writer, asked for a base whose
        field is two bits, writes neither but decimal - which is what the probe's
        ``oss-setf-hex-plain`` row measured of libc++ itself.
        """
        self._basemask = bits & FMTFLAGS["basefield"]
        self._adjustmask = bits & FMTFLAGS["adjustfield"]
        self.alpha = bool(bits & FMTFLAGS["boolalpha"])
        self.plus = bool(bits & FMTFLAGS["showpos"])
        self.upper = bool(bits & FMTFLAGS["uppercase"])
        held = bits & (FMTFLAGS["fixed"] | FMTFLAGS["scientific"])
        self.floatfield = {FMTFLAGS["fixed"]: "fixed",
                           FMTFLAGS["scientific"]: "scientific"}.get(held)

    def flush(self) -> ostream:
        """``flush``: what was written handed on, so that it is out before anything that writes
        to the same place another way - which a line ended by ``"\\n"`` need not be."""
        (self._redirect or self.target).flush()
        return self

    def put(self, char: Any) -> ostream:
        self.write(chr(char) if isinstance(char, int) else str(char))
        return self

    def good(self) -> bool:
        return True


def _is_integer(value: Any) -> bool:
    return hasattr(value, "__index__") and not isinstance(value, float)


def _is_floating(value: Any) -> bool:
    return isinstance(value, float) or type(value).__name__ in ("float32", "float16")


class ostringstream(ostream):
    """``std::ostringstream``: a stream into a string, handed back by ``.str()``.

    It is also ``std::stringstream``'s class here - the translator names both the
    same - so it reads what it has written, from a position of its own that
    ``seekg`` moves and ``str(text)`` resets, as C++'s stringstream does."""

    def __init__(self, initial: str = "") -> None:
        super().__init__(None, "")
        self._stringbuf = streambuf(initial)
        self._original = self._stringbuf
        #: The reading side: the text read from, its position and its state, made when a
        #: program first reads - a stream written to and read from at once keeps both.
        self._read: Any = None

    @property
    def target(self) -> Any:
        return self._stringbuf

    def str(self, text: Any = None) -> str:
        if text is not None:
            self._stringbuf._parts = [str(text)]
            self._read = None  # the position and the state begin again, as C++'s str(s) does
            return ""
        return self._stringbuf.str()

    def _reader(self) -> Any:
        """The reading side over the text written so far, its position and state kept
        from read to read - and its text taken anew each time, so what a later ``<<``
        wrote is there to read, as C++'s one buffer is."""
        if self._read is None:
            from .istreams import istream

            self._read = istream("")
        self._read._text = self.str()
        return self._read

    def extract(self, ctype: str) -> Any:
        return self._reader().extract(ctype)

    def skip_whitespace(self) -> None:
        self._reader().skip_whitespace()

    def getline(self, *args: Any) -> Any:
        """``std::getline(ss, line)`` - the member the free function becomes - and the
        member ``getline(buf, n)`` after it, over what has been written."""
        from .istreams import getline_into, line_of

        if len(args) >= 2:
            return getline_into(self._reader(), args[0], int(args[1]),
                                args[2] if len(args) > 2 else "\n")
        return line_of(self._reader(), args[0] if args else "\n")

    def seekg(self, offset: Any, direction: Any = "beg") -> Any:
        self._reader().seekg(offset, direction)
        return self

    def tellg(self) -> int:
        return self._reader().tellg()

    def clear(self) -> None:
        if self._read is not None:
            self._read.clear()

    def setstate(self, state: int) -> None:
        self._reader().setstate(state)

    def rdstate(self) -> int:
        return self._reader().rdstate()

    def good(self) -> bool:
        return self._read is None or self._read.good()

    def bad(self) -> bool:
        return False

    def eof(self) -> bool:
        return self._read is not None and self._read.eof()

    @property
    def failed(self) -> bool:
        """``fail()``: whether a read of it has failed - the reading side's own state."""
        return self._read is not None and self._read.failed

    def fail(self) -> bool:
        return self.failed

    def __bool__(self) -> bool:
        return not self.failed


#: ``std::stringstream``: the ostringstream that reads too, which it is one class here.
stringstream = ostringstream


#: The words ``std::ios``'s open modes are, which is how a stream here is told what to do with
#: its file: an ``ofstream`` appends when its mode says ``"app"`` and makes the file afresh
#: otherwise. C++ spells them as bits of one word; a translated program only hands the mode
#: over, so the name it wrote is what it gets.
IOS_MODES = ("in", "out", "app", "ate", "binary", "trunc")


class openmode(str):
    """The value ``std::ios::in`` is, and what ``std::ios::in | std::ios::out`` combines
    to.  C++'s openmode is a bitmask its values build with ``|``, so the words are the
    value here - the one a stream is handed, which it still reads name by name, and
    which ``&`` narrows as C++'s mask test does."""

    def __or__(self, other: Any) -> openmode:
        joined = f"{self}|{other}".split("|")
        return openmode("|".join(dict.fromkeys(joined)))

    def __and__(self, other: Any) -> openmode:
        shared = set(str(self).split("|")) & set(str(other).split("|"))
        return openmode("|".join(sorted(shared)))


class _OpenMode:
    """``std::ios``: the open modes a ``std::ifstream`` or ``std::ofstream`` is given, and the
    directions a seek moves in - ``std::ios::in`` is the openmode word ``in``.

    ``in`` cannot be a Python attribute, so the names are answered as they are asked for; a
    name C++ does not have is refused by name rather than answered with nothing.
    """

    def __repr__(self) -> str:
        return "<class std::ios>"

    def __getattr__(self, name: str) -> Any:
        if name == "openmode":
            return openmode  # the type the modes are, which a declaration names
        if name in IOS_MODES:
            return openmode(name)
        if name in ("beg", "cur", "end"):
            return name
        raise AttributeError(f"std::ios has no member {name!r}")


#: ``std::ios`` itself: a value, because ``std::ios::in`` is read off it by name.
ios = _OpenMode()


class _Unopened:
    """Where a stream whose file is not open writes: nowhere, as C++'s failbit discards.

    C++'s ``std::ofstream`` on a path it cannot open - a directory no build made, a file
    nothing permits - sets failbit and every ``<<`` is a no-op; it never raises. ROOT's own
    tests open twenty-six log streams into ``../logs/`` and rely on the silence.
    """

    closed = True

    def write(self, text: str) -> None:
        pass

    def flush(self) -> None:
        pass


#: The one sink a stream whose open failed writes to.
_UNOPENED = _Unopened()


class ofstream(ostream):
    """``std::ofstream``: a stream into a file, made afresh - or added to, ``std::ios::app``.

    An open that fails sets the state C++'s does - ``failbit``, which ``fail()`` and the
    stream's truth answer and every ``<<`` writes through and nowhere, as a stream that
    cannot open discards - and not ``eofbit``, the end of nothing never having been reached.
    """

    def __init__(self, filename: Any = None, mode: Any = None) -> None:
        super().__init__(None, str(filename or ""))
        self._file: TextIO | None = None
        self._failed = False
        if filename is not None:
            self.open(filename, mode)

    def open(self, filename: Any, mode: Any = None) -> None:
        append = "app" in str(mode or "")
        self._name = str(filename)
        try:
            self._file = open(self._name, "a" if append else "w", encoding="utf-8")
        except OSError as error:
            failed(error)
            # The open failed: the stream is bad and its writes are discarded, as C++'s
            # failbit does - it is the same silence ``ifstream`` keeps below.
            self._file = None
            self._failed = True
            return
        self._failed = False

    @property
    def target(self) -> Any:
        if self._file is None:
            return _UNOPENED
        return self._file

    def is_open(self) -> bool:
        return self._file is not None and not self._file.closed

    def fail(self) -> bool:
        """``fail()``: the failbit a failed open set, as C++'s ``ofstream`` does."""
        return self._failed

    def bad(self) -> bool:
        """``bad()``: never - writing to a file Python cannot open is discarded, not broken."""
        return False

    def good(self) -> bool:
        return not self._failed

    def rdstate(self) -> int:
        """``rdstate()``: the failbit a failed open set, or the good bit of an open stream."""
        return IOSTATE["failbit"] if self._failed else IOSTATE["goodbit"]

    def __bool__(self) -> bool:
        """``operator bool``: the stream's truth - false of a stream whose open failed,
        which ``if (!f)`` asks of one."""
        return not self._failed

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

    def flush(self) -> ostream:
        if self.is_open():
            self.target.flush()
        return self

    def _destruct(self) -> None:
        """``~ofstream``: the file closed, which writes out what the stream still holds.

        C++'s stream writes through a buffer of its own, so a program that writes a file in one
        scope and reads it in the same run reads what this closed - ROOT's own tests write a
        header and then load it (``dictgen_base``'s ``myextra.h``).
        """
        self.close()


cout = ostream(None, "stdout", STDOUT)
cerr = ostream(None, "stderr", STDERR)
clog = ostream(None, "stderr", STDERR)


#: ``std::ends``: the NUL that ends a C string in a buffer, written where ``endl`` ends a line.
ends = Manipulator("ends", "\0")
#: ``std::hexfloat``: a floating-point value written as C++'s hexadecimal form.
hexfloat = Manipulator("hexfloat", floatfield="hex")


class ws_type(Manipulator):
    """``std::ws``: the stream's whitespace skipped, and nothing written at all."""

    def apply(self, stream: Any) -> None:
        skip = getattr(stream, "skip_whitespace", None)
        if skip is not None:
            skip()


#: ``std::ws`` itself: applied to a stream, it skips what is blank.
ws = ws_type("ws")


class quoted_type(Manipulator):
    """``std::quoted(text)``: the text written inside its delimiters, every delimiter
    and every escape in it escaped - the form an extraction of ``std::quoted`` reads back."""

    def __init__(self, text: Any = "", *rest: Any) -> None:
        super().__init__("quoted")
        self.delimiter = chr(rest[0]) if rest and isinstance(rest[0], int) else '"'
        escape = chr(rest[1]) if len(rest) > 1 and isinstance(rest[1], int) else "\\"
        marked = str(text).replace(escape, escape + escape)
        marked = marked.replace(self.delimiter, escape + self.delimiter)
        #: What the stream writes: the quoted form itself, since ``<<`` writes what a
        #: manipulator holds, and the quotes are what ``std::quoted`` is for.
        self.text = f"{self.delimiter}{marked}{self.delimiter}"

    def __format__(self, spec: str) -> str:
        """``<< std::quoted(s)`` prints the text in quotes, each delimiter escaped."""
        return format(self.text, spec)

    def __str__(self) -> str:
        return self.text


def quoted(text: Any = "", *rest: Any) -> quoted_type:
    """``std::quoted(s[, delim[, escape]])``: the text in quotes, its delimiter escaped."""
    return quoted_type(text, *rest)


class streambuf:
    """``std::streambuf``: the text a stream reads from or writes into, as one string."""

    def __init__(self, text: Any = "", *, owner: ostream | None = None) -> None:
        self._parts = [str(text)]
        self._owner = owner

    def str(self) -> str:
        return "".join(self._parts)

    def write(self, text: builtins.str) -> None:
        if self._owner is None:
            self._parts.append(text)
        else:
            self._owner.target.write(text)

    def flush(self) -> None:
        if self._owner is not None:
            self._owner.target.flush()

    def sputn(self, text: Any, count: Any = None) -> int:
        """``sputn(s, n)``: ``n`` characters written, and ``n`` back."""
        written = str(text)[: int(count)] if count is not None else str(text)
        self.write(written)
        return len(written)

    def sgetn(self, count: Any) -> builtins.str:
        """``sgetn(s, n)``: the next ``n`` characters, taken out of the buffer."""
        text = self.str()
        taken, self._parts = text[: int(count)], [text[int(count) :]]
        return taken


#: ``std::streampos`` and ``std::streamsize``: a position and a count of characters.
streampos = int
streamsize = int


class ostream_iterator:
    """``std::ostream_iterator<T>``: each value assigned through it is written to a stream.

    C++ assigns through an output iterator - ``*it = value`` or ``std::copy(..., it)`` - so
    the object stores into slot zero by writing the value and then its delimiter. The
    element type is taken from the template argument, though writing through ``<<`` already
    follows the stream's own formatting.
    """

    #: The target type named by the template argument, kept for the class's own record.
    _ctype: str = "double"

    def __init__(self, stream: Any, delimiter: Any = "") -> None:
        self._stream = stream
        self._delimiter = str(delimiter)

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type[ostream_iterator]:
        return type(cls.__name__, (cls,), {"_ctype": str(kind)})

    def __setitem__(self, index: Any, value: Any) -> None:
        self._stream << value
        if self._delimiter:
            self._stream << self._delimiter

    def __deref__(self) -> ostream_iterator:
        """``*it``: the iterator itself, which the assignment writes through."""
        return self

    def __iadd__(self, step: Any = 1) -> ostream_iterator:
        """``++it``: an output iterator does not advance."""
        return self


class istreambuf_iterator:
    """``std::istreambuf_iterator<char>``: a stream's remaining text, read once.

    ``std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>())``
    is the rest of the stream and the translator writes that as ``stream_rest(f)``; the
    name is here for a program that keeps one, and the two iterators a string is built
    from make the text of what the first one reads.
    """

    def __init__(self, source: Any = None) -> None:
        self._rest = "" if source is None else _stream_text(source)

    def __str__(self) -> str:
        return self._rest

    def __eq__(self, other: object) -> bool:
        """Two end iterators are equal, which is how C++ stops a copy of a stream."""
        return isinstance(other, istreambuf_iterator) and other._rest == self._rest


def _stream_text(source: Any) -> str:
    """What a stream or a buffer still holds, as text."""
    rest: Any = getattr(source, "str", None)
    return str(rest()) if rest is not None else str(source)


class _OpenMode2:
    """``std::ios_base``: the open modes ``std::ios`` has, and the three seek directions.

    ``std::ios_base::out`` is ``std::ios::out`` - the same word - and ``beg``/``cur``/``end``
    are what a ``seekg`` moves from, which is what ``std::ios`` also answers here.  The
    format flags and the state bits are what ``setf`` is handed and what ``setstate`` is:
    libc++'s own numbers, so a value written by one reads back the same.
    """

    def __getattr__(self, name: str) -> Any:
        if name in ("beg", "cur", "end"):
            return name
        if name in ("fmtflags", "iostate", "openmode", "seekdir"):
            return _Nested(name)
        if name in FMTFLAGS:
            return FMTFLAGS[name]
        if name in IOSTATE:
            return IOSTATE[name]
        return getattr(ios, name)


class _Nested:
    """One of ``std::ios_base``'s nested types - ``fmtflags``, ``iostate``, ``openmode``,
    ``seekdir`` - a name a declaration spells; the translation holds a value of one as
    the integer bits it is."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return f"<std::ios_base::{self._name}>"


#: ``std::ios_base`` itself, read off for its modes and its seek directions.
ios_base = _OpenMode2()


class iostream(ostream):
    """``std::iostream``: a stream that both reads and writes - a file's, opened both ways."""


class fstream(ostream):
    """``std::fstream(path, mode)``: a file opened for reading and writing - C++'s one
    position in its one sequence, where ``std::getline`` reads and ``<<`` writes.

    ``in`` without the file there fails the open, as C++'s does - a mode that reads
    reads a file that must exist - and ``out`` or ``trunc`` makes the file afresh.  What
    is written goes to the file at the position reading left, and it is the file's when
    the stream closes, which its scope's end does too.
    """

    def __init__(self, filename: Any = None, mode: Any = None) -> None:
        super().__init__(None, "")
        self._path: str | None = None
        self._text = ""
        self._at = 0
        self._failed = False
        self._eof = False
        self._app = False
        self._writing = True
        if filename is not None:
            self.open(filename, mode)

    def open(self, filename: Any, mode: Any = None) -> None:
        """``open(path, mode)``: the file read into the stream - afresh for ``trunc``,
        kept for ``out``, which C++'s plain open does not empty - and the position at
        its start."""
        words = str(mode) if mode is not None else "in|out"  # C++'s default: both ways
        self._app = "app" in words
        self._writing = self._app or "out" in words or "trunc" in words
        try:
            held = open(str(filename), encoding="utf-8", errors="replace")
            with held:
                self._text = "" if "trunc" in words else held.read()
        except OSError:
            if "in" in words:  # C++'s fstream reads a file that is not there: it fails
                self._failed = True
                self._path = None
                return
            self._text = ""  # a mode that only writes makes the file afresh
        self._path, self._failed, self._at, self._eof = str(filename), False, 0, False

    def is_open(self) -> bool:
        return self._path is not None

    def close(self) -> None:
        if self._path is not None:
            self._keep()
            self._path = None

    def _keep(self) -> None:
        """What the stream holds written out to its file, so a reader of the file - in
        this run or after it - reads what C++'s buffer would have flushed at the close."""
        if not self._failed:
            try:
                with open(self._path, "w", encoding="utf-8") as held:  # type: ignore[union-attr]
                    held.write(self._text)
            except OSError:
                pass

    def flush(self) -> ostream:
        """``flush``: what is held written out, as C++'s buffer is emptied to the file."""
        if self._path is not None:
            self._keep()
        return self

    def write(self, text: str) -> None:
        """``<<``: written at the position reading left - C++'s one sequence - or at the
        end in ``app``, and nowhere at all through a stream that cannot write."""
        if self._failed or self._path is None or not self._writing:
            return
        at = len(self._text) if self._app else self._at
        self._text = self._text[:at] + text + self._text[at + len(text) :]
        self._at = at + len(text)

    def getline(self, *args: Any) -> Any:
        """``std::getline(f, line)`` - the member the free function becomes - over the
        file's text, and the member ``getline(buf, n)`` after it, with the state C++'s
        leaves: the end without ``failbit`` where a line was taken, and nothing at all
        through a stream already failed or at its end."""
        from .istreams import getline_into, line_of

        if len(args) >= 2:
            return getline_into(self, args[0], int(args[1]),
                                args[2] if len(args) > 2 else "\n")
        return line_of(self, args[0] if args else "\n")

    def fail(self) -> bool:
        return self._failed

    def bad(self) -> bool:
        return False

    def good(self) -> bool:
        return not (self._failed or self._eof)

    def eof(self) -> bool:
        return self._eof

    def __bool__(self) -> bool:
        return not self._failed

    def _destruct(self) -> None:
        """``~fstream``: the file closed, which writes out what the stream still holds."""
        self.close()


#: ``std::cin``: standard input, read with ``>>``; the text arrives on first use.
class _StandardInput:
    """``std::cin``: what standard input holds, read with ``>>`` as C++'s does."""

    def __init__(self) -> None:
        self._reader: Any = None

    def _stream(self) -> Any:
        if self._reader is None:
            import sys

            from .istreams import istream

            try:
                text = "" if sys.stdin.isatty() else sys.stdin.read()
            except (OSError, ValueError):  # no stdin to read - a captured or closed one
                text = ""
            self._reader = istream(text)
        return self._reader

    def __rshift__(self, target: Any) -> Any:
        """``cin >> x``: the next value read into ``x``, which a statement stores itself."""
        return self._stream()

    def getline(self, delimiter: str = "\n") -> str:
        reader = self._stream()
        return reader.getline(delimiter) if hasattr(reader, "getline") else ""

    def eof(self) -> bool:
        return bool(getattr(self._stream(), "_failed", False))

    def good(self) -> bool:
        return not self.eof()

    def __bool__(self) -> bool:
        return self.good()


cin = _StandardInput()
