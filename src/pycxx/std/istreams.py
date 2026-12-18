"""``std::ifstream`` and ``std::istringstream``: reading numbers and words as ``>>`` does.

``in >> x >> y;`` is translated into one ``extract`` per target, each given
the C++ type of what it reads into: an ``int`` reads an integer, a
``double`` a number, a ``std::string`` a word, a ``char`` one character.
As in C++, whitespace separates what is read, and a read that fails - at
the end of the file, or on text that is not a number - leaves the stream
failed, which ``good()``, ``fail()``, ``eof()`` and the stream's truth say.
"""

from __future__ import annotations

import re
from pathlib import Path as Path
from typing import Any as Any

from .streams import IOSTATE

__all__ = ["istream", "ifstream", "istringstream", "stream_after", "extracted", "find_if",
           "stream_rest"]  # fmt: skip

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
        self._open = True

    def extract(self, ctype: str) -> Any:
        """The next value, read as C++ reads into a ``ctype``; ``0``/``''`` once it has failed."""
        kind = KINDS.get(ctype, "word")
        found = PATTERNS[kind].match(self._text, self._at) if not self._failed else None
        if found is None:
            self._failed = True
            return "" if kind == "word" else 0
        self._at = found.end()
        word = found.group(1)
        if kind == "integral":
            return int(word)
        if kind == "floating":
            return float(word)
        return ord(word) if kind == "char" else word

    @property
    def failed(self) -> bool:
        """``fail()``: whether a read has run out of input or found none of its kind."""
        return self._failed

    def getline(self, *args: Any) -> Any:
        """``std::getline(stream, line[, delim])`` and ``stream.getline(buf, count[, delim])``."""
        if len(args) >= 2:
            return self._getline_into(args[0], int(args[1]), args[2] if len(args) > 2 else "\n")
        delimiter = args[0] if args else "\n"
        if self._at >= len(self._text):
            self._failed = True
            return ""
        stop = chr(delimiter) if isinstance(delimiter, int) else str(delimiter)
        end = self._text.find(stop, self._at)
        end = len(self._text) if end < 0 else end
        line = self._text[self._at : end]
        self._at = end + 1
        return line

    def _getline_into(self, target: Any, count: int, delimiter: Any) -> istream:
        """``istream::getline(char* s, streamsize n[, char delim])``: read into ``target``."""
        line = self.getline(delimiter)
        if not self._failed:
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
            elif isinstance(target, list):
                chars = list(text)
                target[: len(chars)] = chars
                if len(chars) < len(target):
                    target[len(chars)] = "\0"
        return self

    def rest(self) -> str:
        """What ``std::istreambuf_iterator`` s over the stream read: all that is left of it."""
        text = self._text[self._at :]
        self._at = len(self._text)
        return text

    def tellg(self) -> int:
        """``tellg()``: how many bytes into the stream the next read is, or -1 of a failed one."""
        if self._failed:
            return -1
        return len(self._text[: self._at].encode("utf-8"))

    def seekg(self, offset: Any, direction: Any = "beg") -> istream:
        """``seekg(place)`` and ``seekg(offset, std::ios::cur)``: where the next read is, in bytes.

        A stream that has failed stays where it was until it is cleared, and a place outside
        the text fails it.
        """
        if self._failed:
            return self
        text = self._text.encode("utf-8")
        start = {"beg": 0, "cur": self.tellg(), "end": len(text)}[str(direction)]
        place = start + int(offset)
        if 0 <= place <= len(text):
            self._at = len(text[:place].decode("utf-8", errors="ignore"))
        else:
            self._failed = True
        return self

    def clear(self) -> None:
        """``clear()``: the stream can be read again, from where it was."""
        self._failed = False

    def setstate(self, state: int) -> None:
        """``setstate(state)``: the fail or the bad bit fails the stream, as C++'s does; the
        good bit asks nothing, and the end-of-file one this stream derives, as ``eof()`` does."""
        if state & (IOSTATE["failbit"] | IOSTATE["badbit"]):
            self._failed = True

    def rdstate(self) -> int:
        """``rdstate()``: the fail bit of C++'s four when the stream has failed, the good one
        when it has not - the one bit this stream keeps."""
        return IOSTATE["failbit"] if self._failed else IOSTATE["goodbit"]

    def good(self) -> bool:
        return not self._failed

    def fail(self) -> bool:
        return self._failed

    def eof(self) -> bool:
        return self._failed and not self._text[self._at :].strip()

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
        except OSError:
            self._failed = True
            return
        self._at, self._failed, self._open = 0, False, True


class istringstream(istream):
    """``std::istringstream(text)``: a string, read with ``>>``."""

    def __init__(self, text: Any = "") -> None:
        super().__init__(str(text))

    def str(self, text: Any = None) -> str:
        if text is not None:
            self._text, self._at, self._failed = f"{text}", 0, False
            return ""
        return self._text


def extracted(stream: Any, current: Any, ctype: str) -> Any:
    """``in >> x``: the next value, or ``x``'s own where the stream has already failed or fails
    now - which is what C++ leaves in the variable, and sets failbit: it never assigns through
    a stream that is already bad, and an extraction that fails stores nothing."""
    if stream.failed:
        return current
    found = stream.extract(ctype)
    return current if stream.failed else found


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
