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

from .cells import ItemRef, is_holding

__all__ = [
    "CharBuffer",
    "put_char",
    "text_into",
    "filled",
    "copied",
    "pointer_diff",
    "pointer_moved",
    "pointer_order",
    "same_pointer",
]


class _Window:
    """What NumPy is told of an array it is to look at: where it is, its shape and strides, and
    whose memory that is, which stays while the look does and is found from it as any base is."""

    def __init__(self, interface: dict[str, Any], base: Any) -> None:
        self.__array_interface__ = interface
        self.base = base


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
    refused - except one cell against itself, the distance between a place and itself, zero."""
    if later is earlier and is_holding(later):
        return 0
    later, earlier = _from_pointer(later), _from_pointer(earlier)
    if isinstance(later, ItemRef) and isinstance(earlier, ItemRef):
        return _items_apart(later, earlier)
    if not (isinstance(later, np.ndarray) and isinstance(earlier, np.ndarray)):
        raise TypeError(
            "the distance between two pointers is measured here only within one array of "
            "numbers or characters"
        )
    if np.shares_memory(later, earlier) is False and later.size and earlier.size:
        raise ValueError("the distance between two pointers into different arrays, which C "
                         "leaves undefined")  # fmt: skip
    return (_address(later) - _address(earlier)) // later.itemsize


def _items_apart(later: ItemRef, earlier: ItemRef) -> int:
    """How many elements apart two pointers into one container are - the difference of the
    elements they are at, which is what a vector's ``&v[0] + n`` counts in."""
    if later.container is not earlier.container:
        raise ValueError(
            "the distance between two pointers into different arrays, which C leaves undefined"
        )
    return int(later.key) - int(earlier.key)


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
    data = memory_bytes(source)[: int(count)]
    if not isinstance(buffer, np.ndarray) and _item_memory(buffer):
        # A library's fixed-size array - what a field's entry holds - is its items where
        # they are, so the bytes go in one item at a time rather than into a copy.
        _written_items(buffer, data, int(offset))
        return buffer
    if not isinstance(buffer, np.ndarray):
        kept = str(buffer)
        text = data.decode("latin-1", "replace")
        return kept[: int(offset)] + text + kept[int(offset) + len(data):]
    if buffer.dtype.itemsize > 1:
        # A copy of bytes into a numeric array writes whole elements' worth of memory, not
        # one element per byte, as ``memcpy`` does.
        raw = memoryview(buffer).cast("B")
        start = int(offset) * buffer.dtype.itemsize
        raw[start: start + len(data)] = data
        return buffer
    data = data[: len(buffer) - int(offset)]
    buffer[int(offset): int(offset) + len(data)] = np.frombuffer(
        data, dtype=np.uint8).astype(buffer.dtype)
    return buffer


def memory_bytes(value: Any) -> bytes:
    """The bytes a value of memory or text holds: a buffer's own array, or the one-for-one
    text a ``str`` is.

    A ``CharBuffer`` written from numbers keeps them as its items, with no text of its
    own, and a library's fixed-size array keeps them in the width its type gives them;
    both are the memory a ``memcpy`` reads.
    """
    if isinstance(value, str):
        return value.encode("latin-1", "replace")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    held = getattr(value, "value", value)  # a cell, whose value is the string it stands for
    if isinstance(held, str):
        return held.encode("latin-1", "replace")
    tobytes = getattr(held, "tobytes", None)
    if tobytes is not None:
        return tobytes()  # a buffer's own bytes, whichever width the array was made of
    dtype = getattr(held, "dtype", None)
    if dtype is not None:
        return np.asarray(list(held), dtype=dtype).tobytes()
    return bytes(held)


def _item_memory(value: Any) -> bool:
    """Whether a value is memory held as items a store can write to, one at a time."""
    return hasattr(value, "dtype") and hasattr(value, "__setitem__") and not hasattr(
        value, "tobytes"
    )


def _written_items(buffer: Any, data: bytes, offset: int) -> None:
    """``memcpy`` into a value that keeps its items where they are."""
    for at, byte in enumerate(np.frombuffer(data, dtype=np.uint8).astype(buffer.dtype)):
        buffer[offset + at] = byte


def _address(view: np.ndarray[Any, Any]) -> int:
    """Where in memory a view begins, which is what a pointer into an array is."""
    return int(view.__array_interface__["data"][0])


def _memory(view: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The whole array a view is into, however many views there are between them."""
    whole, under = view, view.base
    while under is not None:
        if isinstance(under, np.ndarray):
            whole = under
        under = getattr(under, "base", None)
    return whole


def pointer_moved(pointer: Any, by: Any) -> Any:
    """``p + n``, ``p++`` and ``p - n``: the view of the same array that begins ``by`` elements on.

    A slice is that view while the pointer stays among the elements ahead of it. One past the
    last is a pointer too, which every loop over an array compares with, and one before the first
    is what a loop running down ends on; NumPy gives an empty slice the address it was cut from,
    so these are made with their own, and can be moved back among the elements.
    """
    count = int(by)
    if isinstance(pointer, ItemRef) and not pointer._in_memory():
        # A pointer into a container that is not an array - a vector's element - keeps its
        # container and moves its key, so it still points at the element it was moved to.
        return ItemRef(pointer.container, pointer.key + count)
    if not isinstance(pointer, np.ndarray) or 0 <= count < len(pointer):
        return pointer[count:]
    whole, stride = _memory(pointer), pointer.strides[0]
    at = _address(pointer) + count * stride
    first = _address(whole)
    inside = first <= at < first + whole.nbytes
    ahead = (first + whole.nbytes - at) // stride if inside else 0
    made = {**pointer.__array_interface__, "shape": (ahead, *pointer.shape[1:]),
            "strides": pointer.strides, "data": (at, not pointer.flags.writeable)}  # fmt: skip
    return np.asarray(_Window(made, whole)).view(type(pointer))


def pointer_order(left: Any, right: Any) -> int:
    """Less than nought, nought or more, as ``left`` points before, at or beyond ``right``.

    Of two pointers into one text, which are strings here, the one with less text left is the
    further on; whatever else a pointer may be is compared as it compares itself.
    """
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return _address(left) - _address(right)
    if isinstance(left, ItemRef) and isinstance(right, ItemRef):
        return int(left.key) - int(right.key)
    if isinstance(left, str) and isinstance(right, str) and (
        left.endswith(right) or right.endswith(left)
    ):  # fmt: skip
        return len(right) - len(left)
    return int(left > right) - int(left < right)


def same_pointer(left: Any, right: Any) -> bool:
    """``p == q``: one place in memory, where both are arrays - not whether they hold the same,
    which is what comparing two arrays asks here - and otherwise as the two compare."""
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return _address(left) == _address(right)
    if isinstance(left, ItemRef) and isinstance(right, ItemRef):
        return left.container is right.container and left.key == right.key
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return False
    return bool(left is right or left == right)
