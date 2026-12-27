"""``std::ifstream`` and ``std::istringstream``: reading numbers and words as ``>>`` does.

``in >> x >> y;`` is translated into one ``extract`` per target, each given
the C++ type of what it reads into: an ``int`` reads an integer, a
``double`` a number, a ``std::string`` a word, a ``char`` one character.
As in C++, whitespace separates what is read, and the state is C++'s own
three bits: a read that runs off the end sets ``eofbit`` without failing
when it took its characters first, and one that finds none of its kind
sets ``failbit`` and stores the zero C++11 says a number read as.  A
stream that has already failed or ended stores nothing at all, as the
sentry C++ reads through does.  ``badbit`` never rises, since no read of
text held in one place can break what it reads.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path as Path
from typing import Any as Any

from .cerrno import failed
from .streams import IOSTATE, Manipulator

__all__ = ["istream", "ifstream", "istringstream", "istream_iterator", "stream_after",
           "extracted", "find_if", "quoted_extract", "stream_rest"]  # fmt: skip
#: The whitespace ``>>`` reads through, which the sentry C++'s extraction
#: constructs skips before a value: the blank characters ``<cctype>`` names.
BLANKS = re.compile(r"\s*")

#: What ``>>`` reads for each kind of target: the text it takes, from the front of the rest.
PATTERNS = {
    "integral": re.compile(r"\s*([+-]?\d+)"),
    "floating": re.compile(
        r"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:inf|nan))", re.I
    ),
    "word": re.compile(r"\s*(\S+)"),
    "char": re.compile(r"\s*(\S)"),
}

#: The C++ types, by name, that read as each kind.
KINDS = {
    **dict.fromkeys(
        [
            *"int short long unsigned bool size_t".split(),
            *["long long", "unsigned int", "unsigned long", "unsigned short"],
        ],
        "integral",
    ),
    **dict.fromkeys("double float long double".split(), "floating"),
    **dict.fromkeys(["char", "unsigned char", "signed char"], "char"),
}


class istream:
    """Text read with ``>>``: whitespace-separated, converted to what each target is."""

    def __init__(self, text: str = "") -> None:
        self._text = text
        self._at = 0
        self._failed = False
        #: ``eofbit``: the end of the text reached, which C++ sets without failing a
        #: read that took its characters first.
        self._eof = False
        self._open = True

    def extract(self, ctype: str) -> Any:
        """The next value, read as C++ reads into a ``ctype``.  A read that finds none of
        its kind fails the stream and answers the zero C++11 stores in its place; one
        that consumes to the very end of the text sets ``eofbit`` without failing."""
        kind = KINDS.get(ctype, "word")
        if self._failed:
            return "" if kind == "word" else 0
        found = PATTERNS[kind].match(self._text, self._at)
        if found is None:
            self._failed = True
            blanks = BLANKS.match(self._text, self._at)
            if blanks is not None and blanks.end() >= len(self._text):
                self._eof = True
            return "" if kind == "word" else 0
        self._at = found.end()
        if self._at >= len(self._text):
            self._eof = True
        word = found.group(1)
        if kind == "integral":
            return int(word)
        if kind == "floating":
            return float(word)
        return ord(word) if kind == "char" else word

    def skip_whitespace(self) -> None:
        """The blanks before the next value skipped, as the sentry C++'s extraction
        constructs does - and the end they run into sets ``eofbit``, as that sentry's
        failure does without failing the stream itself."""
        self._at = BLANKS.match(self._text, self._at).end()
        if self._at >= len(self._text):
            self._eof = True

    @property
    def failed(self) -> bool:
        """``fail()``: whether a read has failed the stream - the name the reading side
        of a stream that is written to as it is read answers by too."""
        return self._failed

    def getline(self, *args: Any) -> Any:
        """``std::getline(stream, line[, delim])`` and ``stream.getline(buf, count[, delim])``."""
        if len(args) >= 2:
            return getline_into(self, args[0], int(args[1]), args[2] if len(args) > 2 else "\n")
        return line_of(self, args[0] if args else "\n")

    def rest(self) -> str:
        """What ``std::istreambuf_iterator`` s over the stream read: all that is left of it."""
        text = self._text[self._at :]
        self._at = len(self._text)
        return text

    def tellg(self) -> int:
        """``tellg()``: how many bytes into the stream the next read is, or -1 of a failed
        one - which a stream at its end already is, as C++'s sentry makes it."""
        if self._failed or self._eof:
            return -1
        return len(self._text[: self._at].encode("utf-8"))

    def seekg(self, offset: Any, direction: Any = "beg") -> istream:
        """``seekg(place)`` and ``seekg(offset, std::ios::cur)``: where the next read is, in bytes.

        A stream that has failed stays where it was until it is cleared; the end-of-file
        bit does not survive the seek, as C++'s ``seekg`` clears it first; and a place
        outside the text fails the stream.
        """
        if self._failed:
            return self
        self._eof = False
        text = self._text.encode("utf-8")
        start = {"beg": 0, "cur": self.tellg(), "end": len(text)}[str(direction)]
        place = start + int(offset)
        if 0 <= place <= len(text):
            self._at = len(text[:place].decode("utf-8", errors="ignore"))
        else:
            self._failed = True
        return self

    def clear(self) -> None:
        """``clear()``: the stream good again - every bit taken off, as the state C++'s
        ``clear()`` with none named leaves - and read from where it was."""
        self._failed = False
        self._eof = False

    def setstate(self, state: int) -> None:
        """``setstate(state)``: the state's bits set - the fail and the bad bit fail the
        stream, the end-of-file one marks its end, and the good bit asks nothing."""
        if state & (IOSTATE["failbit"] | IOSTATE["badbit"]):
            self._failed = True
        if state & IOSTATE["eofbit"]:
            self._eof = True

    def rdstate(self) -> int:
        """``rdstate()``: the state's bits - the fail one and the end-of-file one the
        stream keeps, or the good one when neither is set."""
        state = (IOSTATE["failbit"] if self._failed else 0) | (
            IOSTATE["eofbit"] if self._eof else 0
        )
        return state or IOSTATE["goodbit"]

    def good(self) -> bool:
        """``good()``: no bit of the state set at all, as C++'s ``goodbit`` is."""
        return not (self._failed or self._eof)

    def fail(self) -> bool:
        return self._failed

    def bad(self) -> bool:
        """``bad()``: the bit C++ sets when a read breaks its device - which a read of
        text held in one place cannot, so it never rises here."""
        return False

    def eof(self) -> bool:
        """``eof()``: the end of the text reached - ``eofbit``, which C++ sets without
        failing a read that took its characters first."""
        return self._eof

    def is_open(self) -> bool:
        return self._open

    def close(self) -> None:
        self._open = False

    def __bool__(self) -> bool:
        return not self._failed


class ifstream(istream):
    """``std::ifstream(path)``: a file's text, read with ``>>``; not open if it cannot be read."""

    def __init__(self, path: Any = None, *mode: Any) -> None:
        super().__init__("")
        self._open = False
        if path is not None:
            self.open(path)

    def open(self, path: Any, *mode: Any) -> None:
        try:
            self._text = Path(str(path)).read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            # The open failed: failbit and no ``eofbit`` - the end of nothing was never
            # reached - which is the state C++'s ifstream leaves a file it cannot open.
            failed(error)
            self._failed = True
            self._eof = False
            return
        self._at, self._failed, self._eof, self._open = 0, False, False, True


class istringstream(istream):
    """``std::istringstream(text)``: a string, read with ``>>``."""

    def __init__(self, text: Any = "") -> None:
        super().__init__(str(text))

    def str(self, text: Any = None) -> str:
        if text is not None:
            self._text, self._at, self._failed, self._eof = f"{text}", 0, False, False
            return ""
        return self._text


class istream_iterator:
    """``std::istream_iterator<T>``: a stream's values read with ``>>``, until its end.

    A constructed iterator reads its first value at once, as C++'s does, so two
    default iterators are equal and an exhausted one equals either. ``it += 1``
    reads the next value; the last successfully read value stays until the read
    after it fails, which puts the iterator at the end.
    """

    #: The target type each value is extracted as, set by a class using the template.
    _ctype: str = "std::string"

    def __init__(self, stream: Any = None) -> None:
        self._stream = stream
        self._value: Any = None
        self._end = stream is None
        if stream is not None:
            self._read()

    @classmethod
    def __class_getitem__(cls, kind: Any) -> type[istream_iterator]:
        return type(cls.__name__, (cls,), {"_ctype": str(kind)})

    def _read(self) -> None:
        """Read the next value, or mark the iterator at its end when none is left."""
        value = self._stream.extract(self._ctype)
        if self._stream.failed:
            self._end = True
            return
        self._value = value

    def __deref__(self) -> Any:
        """``*it``: the value most recently read."""
        return self._value

    def __iadd__(self, step: int) -> istream_iterator:
        """``++it`` and ``it += n``: read ``step`` more values."""
        for _ in range(int(step)):
            if not self._end:
                self._read()
        return self

    def __add__(self, step: int) -> istream_iterator:
        """``it + n``: a copy of this iterator advanced ``n`` values."""
        after = copy.copy(self)
        return after.__iadd__(step)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, istream_iterator):
            return NotImplemented
        if self._end or other._end:
            return self._end and other._end
        return self._stream is other._stream and self._value == other._value

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = None  # type: ignore[assignment]


def line_of(stream: Any, delimiter: Any = "\n") -> str:
    """``getline``: the next line of a stream's text, with the state C++'s own getline
    leaves.  The end reached without the delimiter sets ``eofbit`` and not ``failbit``;
    the end of a stream that holds no more fails it; and a stream already failed or at
    its end gives nothing back and only sets ``failbit`` - the sentry that reads first."""
    if stream._failed or stream._eof:
        stream._failed = True
        return ""
    if stream._at >= len(stream._text):
        stream._failed = stream._eof = True
        return ""
    stop = chr(delimiter) if isinstance(delimiter, int) else str(delimiter)
    end = stream._text.find(stop, stream._at)
    at_end = end < 0
    end = len(stream._text) if at_end else end
    line = stream._text[stream._at : end]
    stream._at = len(stream._text) if at_end else end + 1
    if at_end:
        stream._eof = True
    return line


def getline_into(stream: Any, target: Any, count: int, delimiter: Any) -> Any:
    """``istream::getline(char* s, streamsize n[, char delim])``: the line read into
    ``target``, ``count - 1`` characters of it at most, and nothing at all where the
    stream has failed - C++'s member getline stores only through a good sentry."""
    line = line_of(stream, delimiter)
    if not stream._failed:
        limit = max(0, count - 1)
        text = line[:limit]
        if hasattr(target, "assign"):
            target.assign(text)
        elif hasattr(target, "value"):
            target.value = text
        elif isinstance(target, bytearray):
            encoded = text.encode("utf-8")
            target[: len(encoded)] = encoded
            if len(encoded) < len(target):
                target[len(encoded)] = 0
        elif hasattr(target, "shape"):
            # ``char buf[n]`` - once the dialect counts getline among its buffer methods -
            # and ``new char[n]``: memory a ``char*`` points into, which the line is
            # written into in place, bytes and the NUL C++ ends one behind them, by the
            # same write ``strcpy`` uses.
            from .buffers import text_into

            text_into(target, text)
        elif isinstance(target, list):
            chars = list(text)
            target[: len(chars)] = chars
            if len(chars) < len(target):
                target[len(chars)] = "\0"
    return stream


def extracted(stream: Any, current: Any, ctype: str) -> Any:
    """``in >> x``: the next value stored in ``x``, by C++'s own rules for a read that
    cannot be made.  A stream already failed or at its end stores nothing and only
    sets ``failbit`` - the sentry C++ reads through, which also fails a stream whose
    blank space runs out - and an extraction that finds none of its kind fails the
    stream and stores the zero C++11 says a number read as.  A manipulator among the
    targets - ``in >> std::ws`` - is applied to the stream and never read into."""
    if isinstance(current, Manipulator):
        current.apply(stream)
        return current
    extract = getattr(stream, "extract_for", None)
    if extract is not None:
        return extract(ctype, current)
    if stream.failed or stream.eof():
        stream.setstate(IOSTATE["failbit"])
        return current
    stream.skip_whitespace()
    if stream.eof():
        stream.setstate(IOSTATE["failbit"])
        return current
    return stream.extract(ctype)


def quoted_extract(stream: Any, current: Any, delimiter: str = '"', escape: str = "\\") -> Any:
    """``in >> std::quoted(s)``: the quoted form read and stored in ``s`` - the
    delimiter, and every delimiter and escape inside it escaped, taken back off -
    the form ``<< std::quoted(s)`` writes, so a value written and read back round-trips.

    A stream that has already failed or ended stores nothing, as the sentry every
    extraction reads through; a text that does not open with its delimiter fails the
    stream and stores nothing; and one that ends before the delimiter closes fails it
    at the end of the file.
    """
    if stream.failed or stream.eof():
        stream.setstate(IOSTATE["failbit"])
        return current
    stream.skip_whitespace()
    if stream.eof():
        stream.setstate(IOSTATE["failbit"])
        return current
    text, at = stream._text, stream._at
    if at >= len(text) or text[at] != delimiter:
        stream._at = min(at + 1, len(text))  # the delimiter C++'s own read takes
        stream.setstate(IOSTATE["failbit"])
        return current
    chars: list[str] = []
    at += 1
    taken = False
    while at < len(text):
        char = text[at]
        at += 1
        if char == delimiter:
            taken = True
            break
        if char == escape and at < len(text):
            char = text[at]  # the escaped character itself, whatever it was
            at += 1
        chars.append(char)
    stream._at = at
    if not taken:
        stream.setstate(IOSTATE["failbit"] | IOSTATE["eofbit"])
        return current
    if at >= len(text):
        stream._eof = True  # the closing delimiter was the last of the text
    return "".join(chars)


def stream_after(stream: Any, *stored: Any) -> Any:
    """The stream a read inside an expression read from, once what it read has been stored.

    ``while (in >> a >> b)`` tests the stream after both reads, as C++'s
    ``>>`` returns it; the reads are this call's arguments, made in order.
    """
    return stream


def find_if(first: Any, last: Any, predicate: Any) -> Any:
    """``std::find_if``: the first item from ``first`` on that ``predicate`` holds for, else None.

    ``first`` is anything Python iterates; ``last`` is where to stop, when an
    item is it. The item found is what dereferencing the iterator gives.
    """
    for item in first:
        if last is not None and item is last:
            break
        if predicate(item):
            return item
    return None


def stream_rest(stream: Any) -> str:
    """``std::string(std::istreambuf_iterator<char>(f), {})``: the rest of the stream."""
    return str(stream.rest())
