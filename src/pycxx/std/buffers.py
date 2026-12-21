"""Character buffers: the memory ``new char[n]`` hands out, which C writes into in place.

A ``const char*`` naming a literal, a ``char name[20]`` and a ``std::string``
are Python ``str`` here, and a function that "writes" one gives its variable
a new string. Memory from ``new char[n]`` is different: a program keeps
pointers into it (``fName``, ``p = buf + 3``) and writes through any of
them, so it must be one object every pointer shares. A :class:`CharBuffer`
is that object - a NumPy array of bytes, so ``buf + 3`` is the view
``buf[3:]`` into the same memory, as for an array of numbers - that reads as
the C string it holds wherever text is wanted (``printf("%s")``, a
``TString`` made of it, ``strlen``).

:func:`put_char` and :func:`text_into` are the writes: into a buffer in
place, and - where what a ``char*`` holds is a string Python cannot change -
the new string for its variable, or a refusal where the variable is not the
one the caller sees.
"""

from __future__ import annotations

from typing import Any as Any

import numpy as np

__all__ = ["CharBuffer", "put_char", "text_into", "filled", "copied", "pointer_diff"]


class CharBuffer(np.ndarray):  # type: ignore[misc]
    """``new char[n]``: bytes in place, read as the C string they hold."""

    def __new__(cls, size: Any, dtype: Any = np.int8) -> CharBuffer:
        made: CharBuffer = np.zeros(int(size), dtype=dtype).view(cls)
        return made

    def __str__(self) -> str:
        """The C string: the bytes up to the first NUL, as Latin-1 (one char, one byte)."""
        raw: bytes = np.asarray(self).astype(np.uint8).tobytes()
        return raw.split(b"\0", 1)[0].decode("latin-1")

    def __getitem__(self, index: Any) -> Any:
        """A byte read as the ``int`` C promotes a ``char`` to - not a NumPy byte, whose
        arithmetic would wrap at 256 - and a slice as the view a pointer into it is."""
        found = super().__getitem__(index)
        return int(found) if isinstance(found, np.integer) else found

    def __bool__(self) -> bool:
        """A pointer to memory is not null - whatever bytes it holds, ``if (p)`` is true."""
        return True

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)

    def __repr__(self) -> str:
        return f"CharBuffer({str(self)!r})"


def put_char(buffer: Any, index: Any, char: Any) -> Any:
    """``p[i] = c`` through a ``char*``: into the buffer it points into, in place.

    A page's bytes are a buffer of its own - a ``bytearray`` the translator was handed, which
    a page sink packs into - as much as memory from ``new char[n]``, so both are written
    through where they lie.
    """
    from .cells import is_holding, set_byte

    if is_holding(buffer):
        # ``((char *)&v)[i] = c``: a byte of the number a cell holds, written back into it.
        return set_byte(buffer, index, char)
    if isinstance(buffer, (bytearray, memoryview)):
        buffer[int(index)] = int(char) & 0xFF
        return char
    if not isinstance(buffer, np.ndarray):
        raise TypeError(
            "writing a character through a char* that holds a string Python cannot change in "
            "place; only memory from new char[n] is written through a pointer here"
        )
    byte = int(char) & 0xFF  # wrapped to the char's width, as C stores it
    buffer[int(index)] = byte - 256 if byte > 127 and buffer.dtype == np.int8 else byte
    return char


def text_into(buffer: Any, text: Any, passed: bool = False) -> Any:
    """``strcpy(buffer, text)`` and kin: ``text`` and its NUL written into the buffer in place,
    which is handed back; or, for a string - ``char name[20]`` - the text itself, for the
    variable to hold. A string the caller passed (``passed``) has no variable here to give it
    to, and is refused."""
    if not isinstance(buffer, np.ndarray):
        if passed:
            raise TypeError(
                "writing a string into a buffer the caller passed, which here is text Python "
                "cannot change in place; pass memory from new char[n] instead"
            )
        return str(text)
    data = str(text).encode("latin-1", "replace")
    if len(data) >= len(buffer):
        raise IndexError(
            f"writing {len(data) + 1} bytes into a buffer of {len(buffer)}, past its end, which "
            "C leaves undefined"
        )
    buffer[: len(data)] = np.frombuffer(data, dtype=np.uint8).astype(buffer.dtype)
    buffer[len(data)] = 0
    return buffer


def pointer_diff(later: Any, earlier: Any) -> int:
    """``q - p`` of two pointers into one array - views of it here: how many elements apart
    they are. A pointer at one element of an array - ``auto pos = buffer; pos += 3`` - is
    measured as well: it is the array from its own element on, so the distance is counted from
    where it points. Anything else (text, a cell, an object) is no array to measure in, and is
    refused."""
    later, earlier = _from_pointer(later), _from_pointer(earlier)
    if not (isinstance(later, np.ndarray) and isinstance(earlier, np.ndarray)):
        raise TypeError(
            "the distance between two pointers is measured here only within one array of "
            "numbers or characters"
        )
    if np.shares_memory(later, earlier) is False and later.size and earlier.size:
        raise ValueError("the distance between two pointers into different arrays, which C "
                         "leaves undefined")  # fmt: skip
    start: int = later.__array_interface__["data"][0] - earlier.__array_interface__["data"][0]
    return int(start // later.itemsize)


def _from_pointer(where: Any) -> Any:
    """The array from ``where`` on, where ``where`` is a pointer at one of its elements.

    ``unsigned char buffer[52]; auto pos = buffer; pos += n`` leaves ``pos`` a pointer at the
    element ``n`` along, and ``pos - buffer`` is how far along it went: the pointer is the
    array from its own element on, and no element is copied to measure it.
    """
    container = getattr(where, "container", None)
    key = getattr(where, "key", None)
    if isinstance(container, np.ndarray) and isinstance(key, int) and 0 <= key <= container.size:
        return container[key:]
    return where


def _bits_into(holder: Any, source: Any, count: Any) -> int:
    """The first ``count`` bytes of ``source``'s representation, as the whole number a
    cell holds - the bitwise copy ``memcpy(&n, &x, sizeof(x))`` makes of a value the
    program keeps in a cell."""
    import struct

    value = source.value if hasattr(source, "value") and not callable(
        getattr(source, "value", None)) else source
    if isinstance(value, bool):
        bits = bytes([int(value)])
    elif isinstance(value, int):
        bits = int(value).to_bytes(8, "little")
    elif isinstance(value, float):
        bits = struct.pack("<d", value)
    else:
        bits = str(value).encode("latin-1", "replace")
    return int.from_bytes(bits[: int(count)], "little")


def filled(buffer: Any, fill: Any, count: Any, offset: Any = 0) -> Any:
    """``memset(buffer, c, n)``: the first ``n`` characters ``c`` from ``offset``, the
    rest of the buffer kept - written into memory in place, or, for a string a variable
    holds, the new text of it."""
    text = chr(int(fill)) * int(count)
    if hasattr(buffer, "value") and not isinstance(buffer, (str, np.ndarray)):
        # A cell: its whole number, the count's low bytes of the fill written into it.
        buffer.value = int.from_bytes(bytes([int(fill) & 0xFF]) * int(count), "little")
        return buffer
    if not isinstance(buffer, np.ndarray):
        kept = str(buffer)
        return kept[: int(offset)] + text + kept[int(offset) + int(count):]
    data = text.encode("latin-1", "replace")[: len(buffer) - int(offset)]
    buffer[int(offset): int(offset) + len(data)] = np.frombuffer(
        data, dtype=np.uint8).astype(buffer.dtype)
    return buffer


def copied(buffer: Any, source: Any, count: Any, offset: Any = 0) -> Any:
    """``memcpy`` - and ``memmove``, whose overlap a copy of the text handles, as
    Python's own strings give: the first ``n`` of ``source`` from ``offset``, the rest
    of the buffer kept."""
    if hasattr(buffer, "value") and not isinstance(buffer, (str, np.ndarray)):
        # A cell: the bitwise copy of the source's bytes, as memcpy of a value makes.
        buffer.value = _bits_into(buffer, source, count)
        return buffer
    text = str(source)[: int(count)]
    if not isinstance(buffer, np.ndarray):
        kept = str(buffer)
        return kept[: int(offset)] + text + kept[int(offset) + int(count):]
    data = text.encode("latin-1", "replace")[: len(buffer) - int(offset)]
    buffer[int(offset): int(offset) + len(data)] = np.frombuffer(
        data, dtype=np.uint8).astype(buffer.dtype)
    return buffer
