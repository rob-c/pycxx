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

__all__ = ["CharBuffer", "put_char", "text_into", "pointer_diff", "pointer_moved", "pointer_order",
           "same_pointer"]  # fmt: skip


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
    """``p[i] = c`` through a ``char*``: into the buffer it points into, in place."""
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
    they are. Anything else (text, a cell, an object) is no array to measure in, and is
    refused."""
    if not (isinstance(later, np.ndarray) and isinstance(earlier, np.ndarray)):
        raise TypeError(
            "the distance between two pointers is measured here only within one array of "
            "numbers or characters"
        )
    if np.shares_memory(later, earlier) is False and later.size and earlier.size:
        raise ValueError("the distance between two pointers into different arrays, which C "
                         "leaves undefined")  # fmt: skip
    return (_address(later) - _address(earlier)) // later.itemsize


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
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return False
    return bool(left is right or left == right)
