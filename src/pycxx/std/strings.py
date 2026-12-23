"""C strings and ``std::string`` as Python ``str``, with C's functions over them.

A ``char name[20]``, a ``const char*`` and a ``std::string`` all become a
Python ``str`` here; ``sprintf(name, ...)`` and ``strcpy(name, ...)`` become
assignments to ``name``. What is left is the functions that read strings:
``strlen``, ``strcmp``, ``atoi``, ``std::to_string`` (which formats a double
with ``%f``, as C++ says), and the ``std::string`` members the translator
rewrites to Python when the type says a value is a string.
"""

from __future__ import annotations

import re
import string as characters_of
from collections.abc import Callable as Callable
from typing import Any as Any

import numpy as np

from pycxx.platform import active as _platform_active

from .buffers import CharBuffer as CharBuffer
from .buffers import memory_bytes as memory_bytes
from .buffers import pointer_diff as pointer_diff
from .buffers import pointer_moved as pointer_moved
from .buffers import pointer_order as pointer_order
from .buffers import put_char as put_char
from .buffers import same_pointer as same_pointer
from .buffers import text_into as text_into
from .ranges import combined_at_once, copied_at_once

__all__ = [
    "with_char",
    "put_char",
    "text_into",
    "std_member",
    "pointer_diff",
    "pointer_moved",
    "pointer_order",
    "same_pointer",
    "strlen",
    "strcmp",
    "strncmp",
    "memcmp",
    "strcasecmp",
    "strstr",
    "strchr",
    "strrchr",
    "atoi",
    "atol",
    "atof",
    "malloc",
    "calloc",
    "free",
    "stoi",
    "stod",
    "to_string",
    "char_at",
    "chars_of",
    "str_compare",
    "npos",
    "find",
    "rfind",
    "substr",
    "cstr",
    "find_first_of",
    "find_last_of",
    "find_first_not_of",
    "find_last_not_of",
    "resize",
    "capacity",
    "tolower",
    "toupper",
    "isalnum",
    "isalpha",
    "isblank",
    "iscntrl",
    "isdigit",
    "isgraph",
    "islower",
    "isprint",
    "ispunct",
    "isspace",
    "isupper",
    "isxdigit",
    "transformed",
    "char_pointer",
]

#: How wide a ``size_t`` is: the platform's word, whose positions the standard counts
#: modulo - 64 bits on the reference platform, as :mod:`pycxx.platform` has it.
_SIZE_T = 2**_platform_active().pointer_bits


class _SizeType(int):
    """A ``size_t``: a count whose arithmetic wraps at the platform's word, as C++'s does.

    ``npos + 1`` is zero - the count a ``size_t`` starts from again - and not 2**64,
    which no position a ``find`` answers or a loop over a string reaches.
    """

    def __add__(self, other: Any) -> _SizeType:
        return _SizeType((int(self) + int(other)) % _SIZE_T)

    __radd__ = __add__

    def __sub__(self, other: Any) -> _SizeType:
        return _SizeType((int(self) - int(other)) % _SIZE_T)

    def __rsub__(self, other: Any) -> _SizeType:
        return _SizeType((int(other) - int(self)) % _SIZE_T)

    def __mul__(self, other: Any) -> _SizeType:
        return _SizeType((int(self) * int(other)) % _SIZE_T)

    __rmul__ = __mul__


#: ``std::string::npos``: what ``find`` gives back when there is nothing to find - a
#: ``size_t``, whose arithmetic wraps as the standard's does, at the platform's width.
npos = _SizeType(2**_platform_active().pointer_bits - 1)


def cstr(value: Any) -> str:
    """Anything a macro treats as text - a TString, a char, None - as a Python ``str``."""
    if value is None:
        return ""
    if isinstance(value, int):
        return chr(value)
    return str(value).split("\x00", 1)[0]


def char_pointer(value: Any) -> Any:
    """``(char *)value``: text from what is a character, and the object itself from an object.

    C++'s ``char *`` is an address, so casting an object to one names the object's first byte
    and casting back to the object's class gives the object again - ROOT's own
    ``TDirectory::CloneObject`` makes an object as ``(char *)f.IsA()->New()``, moves it by the
    base class's offset and casts it back. A ``str`` here is text and stays text.

    A null pointer stays null: C tests a ``char *`` against null, and a loop like
    ``while ((direntry = (char *)GetDirEntry(dirp)))`` ends at one - an empty string
    would be an entry the loop kept reading. What takes text treats ``None`` as ``cstr``
    does, and ``printf`` answers glibc's ``(null)``.
    """
    if value is None:
        return None
    if isinstance(value, int):
        return cstr(value)
    if hasattr(value, "__len__") and hasattr(value, "__getitem__"):
        return value  # text, or a buffer of characters: indexing it reads them
    from .cells import ObjectAddress

    return ObjectAddress(value)


def strlen(text: Any) -> int:
    if isinstance(text, float):
        raise TypeError(f"expected a C string, not {type(text).__name__}")
    return len(cstr(text))


def _compare(a: str, b: str) -> int:
    return (a > b) - (a < b)


def strcmp(a: Any, b: Any) -> int:
    """C's ``strcmp``: negative, zero or positive, as ``a`` sorts before, with or after ``b``."""
    return _compare(cstr(a), cstr(b))


def strncmp(a: Any, b: Any, count: int) -> int:
    return _compare(cstr(a)[: int(count)], cstr(b)[: int(count)])


def memcmp(a: Any, b: Any, count: Any) -> int:
    """C's ``memcmp``: the first of ``count`` bytes that differ, ``a``'s as an unsigned
    character minus ``b``'s - or zero where none does.

    Not ``strcmp``'s question: a ``std::string``, a ``char[]`` and the memory ``new char[n]``
    hands out all hold bytes, and a NUL in them is a byte like any other. A ``str``'s
    characters are the bytes, one for one (:mod:`.buffers`), and a buffer's are its array's.
    """
    limit = int(count)
    left, right = _bytes_of(a)[:limit], _bytes_of(b)[:limit]
    for one, other in zip(left, right, strict=False):
        if one != other:
            return one - other
    return 0


def _bytes_of(value: Any) -> bytes:
    """The bytes a value of memory or text holds - what ``memcpy`` of it would read."""
    return memory_bytes(value)


def str_compare(text: Any, *given: Any) -> int:
    """``s.compare(t)``, ``s.compare(pos, n, t)`` and ``s.compare(pos, n, t, tpos, tn)``; with a
    count last and no place before it, the first ``tn`` characters of ``t``."""
    if len(given) == 1:
        return strcmp(text, given[0])
    start, count, other, *part = given
    if part:
        begins, size = part if len(part) == 2 else (0, part[0])
        other = substr(other, begins, size)
    return strcmp(substr(text, start, count), other)


def chars_of(text: Any, *given: Any) -> str:
    """``std::string(p, n)``, the ``n`` characters from where ``p`` points, a NUL no end to them;
    and ``std::string(s, pos, n)`` of a string, ``n`` of it from ``pos``."""
    if len(given) == 2:
        return substr(text, *given)
    count = int(given[0])
    if isinstance(text, str):
        return text[:count]
    if isinstance(text, np.ndarray):
        raw: bytes = np.asarray(text[:count]).astype(np.uint8).tobytes()
        return raw.decode("latin-1")
    return cstr(text)[:count]


def strcasecmp(a: Any, b: Any) -> int:
    return _compare(cstr(a).lower(), cstr(b).lower())


def strstr(haystack: Any, needle: Any) -> str | None:
    """C's ``strstr``: the rest of ``haystack`` from where ``needle`` is, or ``None``."""
    text = cstr(haystack)
    at = text.find(cstr(needle))
    return None if at < 0 else text[at:]


def strchr(haystack: Any, char: Any) -> str | None:
    return strstr(haystack, cstr(char))


def strrchr(haystack: Any, char: Any) -> str | None:
    """C's ``strrchr``: the rest of ``haystack`` from the last ``char`` in it, or ``None``."""
    text = cstr(haystack)
    at = text.rfind(cstr(char))
    return None if at < 0 else text[at:]


def _leading(text: Any, pattern: str) -> str:
    found = re.match(pattern, cstr(text).lstrip())
    return found.group() if found else ""


def atoi(text: Any) -> int:
    """C's ``atoi``: the integer the text starts with, ``0`` if none."""
    digits = _leading(text, r"[+-]?\d+")
    return int(digits) if digits else 0


atol = atoi


def malloc(size: Any) -> bytearray:
    """C's ``malloc(n)``: a mutable byte buffer of ``n`` zero bytes."""
    return bytearray(max(0, int(size)))


def calloc(count: Any, size: Any) -> bytearray:
    """C's ``calloc(count, size)``: a zeroed byte buffer."""
    return bytearray(max(0, int(count) * int(size)))


def free(ptr: Any) -> None:
    """C's ``free(ptr)``: Python reclaims the buffer when nothing references it."""
    del ptr


def atof(text: Any) -> float:
    """C's ``atof``: the number the text starts with, ``0.0`` if none."""
    number = _leading(text, r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:inf|nan)")
    return float(number) if number else 0.0


def stoi(text: Any, *rest: Any) -> int:
    """``std::stoi``, which throws where ``atoi`` gives ``0``."""
    digits = _leading(text, r"[+-]?\d+")
    if not digits:
        raise ValueError(f"std::stoi: {cstr(text)!r} does not start with a number")
    return int(digits)


def stod(text: Any, *rest: Any) -> float:
    if not _leading(text, r"[+-]?(?:\d|\.\d|inf|nan)"):
        raise ValueError(f"std::stod: {cstr(text)!r} does not start with a number")
    return atof(text)


def to_string(value: Any) -> str:
    """``std::to_string``: an integer as digits, a floating value with ``%f``."""
    if isinstance(value, bool) or hasattr(value, "__index__"):
        return str(int(value))
    return f"{float(value):f}"


def char_at(text: Any, index: Any) -> int:
    """``s[i]`` of a string, as the ``char`` - a number - C++ gives; of a buffer, the byte
    there, a NUL or past one included - and of an object's bytes, the member starting there.

    At a string's end the answer is the NUL C++ defines ``operator[]`` to read there,
    which a C loop over a ``char *`` ends on. Past the end - where ``at()`` throws
    ``std::out_of_range``, which the host maps to ``IndexError`` - the read raises with
    libstdc++'s sentence rather than inventing the zero no C++ read is defined to give.
    """
    if isinstance(text, CharBuffer):
        return int(text[int(index)])
    from .cells import ObjectBytes, byte_of, is_holding

    if is_holding(text):
        # ``((char *)&v)[i]``: the bytes of the number a cell holds, at the width it was
        # declared with - which is how a split column is packed from its values.
        return byte_of(text, index)
    if isinstance(text, ObjectBytes):
        # ``*(char *)((char *)obj + off)``: the object's byte at that offset, which is its
        # member's value - a class's own bytes are the members starting there.
        return int(text[int(index)])
    if not isinstance(text, str):
        if isinstance(text, (bytes, bytearray, memoryview, list, tuple)) or hasattr(text, "dtype"):
            # A buffer of bytes that is neither of the two above: what a cast of a numeric
            # buffer gives - an array of bytes - which is indexed as the two above are.
            return int(text[int(index)])
        # A string-like object such as TString: read through its C string text.
        text = cstr(text)
    at = int(index)
    if at < len(text):
        return ord(text[at])
    if at == len(text):
        return 0
    raise IndexError(
        f"basic_string::at: __n (which is {at}) >= this->size() (which is {len(text)})"
    )


def with_char(text: Any, index: Any, char: Any, terminated: bool) -> str:
    """``s[i] = c``: the string with its character ``i`` made ``c``, which the variable is
    given in place of the string Python cannot change.

    A C string - ``terminated`` - is its characters up to the first NUL, the
    rest of its buffer taken to be zeros: a NUL written inside it ends it
    there, one written past its end changes nothing, and a character written at
    its end, where its NUL was, makes it one longer. A ``std::string`` keeps a
    NUL written inside it. Any other character written past the end of either
    is refused: what C++ would find between is not kept.
    """
    if isinstance(text, CharBuffer):  # memory: written in place, the same buffer kept
        put_char(text, index, char)
        return text
    string = cstr(text)
    at, code = int(index), int(char) % 256
    if terminated and not code:
        return string[:at]
    if at < len(string):
        return string[:at] + chr(code) + string[at + 1 :]
    if at == len(string) and terminated:
        return string + chr(code)
    raise IndexError(
        f"writing character {at} of a string {len(string)} long, past its end, whose bytes a "
        "Python string does not keep"
    )


def find(text: Any, what: Any, start: int = 0) -> int:
    """``std::string::find``: where ``what`` first is, or :data:`npos`."""
    at = cstr(text).find(cstr(what), int(start))
    return npos if at < 0 else at


def rfind(text: Any, what: Any, start: int = npos) -> int:
    string = cstr(text)
    at = string.rfind(cstr(what), 0, min(int(start), len(string)) + len(cstr(what)))
    return npos if at < 0 else at


def substr(text: Any, start: int = 0, count: int = npos) -> str:
    """``std::string::substr(start, count)``."""
    string = cstr(text)
    begin = int(start)
    if begin > len(string):
        raise IndexError(f"substr starts at {begin}, past the end of a string {len(string)} long")
    return string[begin : begin + min(int(count), len(string))]


def _first(text: Any, chars: Any, start: Any, inside: bool) -> int:
    string, wanted = cstr(text), cstr(chars)
    for at in range(int(start), len(string)):
        if (string[at] in wanted) == inside:
            return at
    return npos


def _last(text: Any, chars: Any, start: Any, inside: bool) -> int:
    string, wanted = cstr(text), cstr(chars)
    for at in range(min(int(start), len(string) - 1), -1, -1):
        if (string[at] in wanted) == inside:
            return at
    return npos


def find_first_of(text: Any, chars: Any, start: Any = 0) -> int:
    """``s.find_first_of(chars)``: where the first of any of ``chars`` is, or :data:`npos`."""
    return _first(text, chars, start, True)


def find_first_not_of(text: Any, chars: Any, start: Any = 0) -> int:
    return _first(text, chars, start, False)


def find_last_of(text: Any, chars: Any, start: Any = npos) -> int:
    """``s.find_last_of(chars)``: where the last of any of ``chars`` is, or :data:`npos`."""
    return _last(text, chars, start, True)


def find_last_not_of(text: Any, chars: Any, start: Any = npos) -> int:
    return _last(text, chars, start, False)


def capacity(text: Any) -> int:
    """``s.capacity()``: the characters the string can hold without allocating, as
    libc++'s does - the 22 its small buffer keeps, or the size its growth rounds a
    longer one to, measured of the machine's own library."""
    count = len(str(text))
    return 22 if count <= 22 else (count // 16 + 1) * 16 - 1


def resize(text: Any, count: Any, fill: Any = 0) -> str:
    """``s.resize(n[, c])``: cut to ``n`` characters, or padded to them with ``c`` (a NUL)."""
    string, size = cstr(text), int(count)
    return string[:size] + cstr(fill) * max(size - len(string), 0)


def tolower(char: Any) -> int:
    """C's ``tolower`` of a character, which is a number."""
    return ord(chr(int(char)).lower()) if 0 <= int(char) < 128 else int(char)


def toupper(char: Any) -> int:
    return ord(chr(int(char)).upper()) if 0 <= int(char) < 128 else int(char)


def _asking(characters: str) -> Callable[[Any], int]:
    """One of ``<cctype>``'s questions: is a character, a number, one of these?"""
    numbers = frozenset(map(ord, characters))
    return lambda char: int(int(char) in numbers)


_PUNCTUATION = characters_of.punctuation
_LETTERS, _DIGITS = characters_of.ascii_letters, characters_of.digits

#: ``<cctype>``: what kind of character one is, in the "C" locale every program starts in.
isalnum, isalpha, isdigit = _asking(_LETTERS + _DIGITS), _asking(_LETTERS), _asking(_DIGITS)
isupper = _asking(characters_of.ascii_uppercase)
islower = _asking(characters_of.ascii_lowercase)
isxdigit = _asking(characters_of.hexdigits)
isgraph = _asking(_LETTERS + _DIGITS + _PUNCTUATION)
isprint = _asking(_LETTERS + _DIGITS + _PUNCTUATION + " ")
ispunct, isspace, isblank = _asking(_PUNCTUATION), _asking(" \t\n\v\f\r"), _asking(" \t")
iscntrl = _asking("".join(map(chr, (*range(32), 127))))


def _same(item: Any) -> Any:
    return item


def transformed(source: Any, start: Any, stop: Any, target: Any, at: Any, op: Any,
                other: Any = None, begin: Any = 0) -> Any:  # fmt: skip
    """``std::transform(first, last, out, op)``: ``target`` with ``op`` of each source item.

    A string is rebuilt, one ``char`` (a number) at a time, and handed back
    for the translation to store; a container is written in place. With no
    ``op`` it is ``std::copy``, and with an ``other`` range, read from ``begin`` on,
    ``op`` is of an item of each.
    """
    if other is not None:
        count = (len(source) if stop is None else int(stop)) - int(start)
        ranges = (source, int(start)), (other, int(begin)), (target, int(at))
        return _combined(ranges, count, op)
    if at is None:
        return _appended(source, start, stop, target, op)
    if op is None and copied_at_once(source, int(start), stop, target, int(at)):
        return target
    return _each(source, start, stop, target, at, _same if op is None else op)


def _appended(source: Any, start: Any, stop: Any, target: Any, op: Any) -> Any:
    """``std::copy``/``std::transform`` into a ``std::back_inserter``: each item put at the end.

    An insert iterator is no place in the container but the container itself, which grows
    as the algorithm walks - so a copy onto a vector that already holds some is that vector
    longer, not its first elements overwritten.
    """
    if isinstance(source, str):
        items: list[Any] = [ord(letter) for letter in cstr(source)][int(start) : stop]
    else:
        items = list(source[int(start) : stop])
    for item in items:
        target.push_back(item if op is None else op(item))
    return target


def _each(source: Any, start: Any, stop: Any, target: Any, at: Any, op: Any) -> Any:
    """``std::transform`` of one range, an item at a time."""
    if isinstance(source, str) or isinstance(target, str):
        codes = [ord(c) for c in cstr(source)][int(start) : stop]
        made = "".join(chr(int(op(code)) % 256) for code in codes)
        text, begin = cstr(target), int(at)
        return text[:begin] + made + text[begin + len(made) :]
    items = list(source[int(start) : stop])
    for offset, item in enumerate(items):
        target[int(at) + offset] = op(item)
    return target


def _combined(ranges: tuple[tuple[Any, int], ...], count: int, op: Any) -> Any:
    """``std::transform`` of two ranges: ``op`` of their items, pair by pair."""
    (first, one), (second, two), (target, at) = ranges
    whole = getattr(op, "whole", None)
    if whole is None or not combined_at_once(ranges, count, *whole):
        for offset in range(count):
            target[at + offset] = op(first[one + offset], second[two + offset])
    return target


def std_member(obj: Any, name: str) -> Any:
    """``x.empty()``, ``x.size()``, ``x.length()`` of what the translator could not type: of
    a string or a container - a ``str``, a list, an array here - what the standard's gives;
    of anything else, its own method of that name."""
    if isinstance(obj, (str, list, tuple, dict)) or type(obj).__name__ == "ndarray":
        return len(obj) == 0 if name == "empty" else len(obj)
    return getattr(obj, name)()
