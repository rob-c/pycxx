"""Memory a ``void *`` stands for, and the widths C++ converts between as it stores.

Three things ROOT's own ``RColumnElement.hxx`` writes, and the translator has to mean the
same: a page's bytes read as the words they are (``reinterpret_cast<uint32_t *>(void *)``),
a width a template's own parameter gives a type (``RByteSwap<N>::value_type``), and a
``long`` stored in an ``int``, which C++ truncates rather than refusing.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from pycxx import Dialect, run_source, translate
from pycxx.ctype import CType
from pycxx.runtime.namespace import HostNamespace
from pycxx.std.containers import reinterpreted

#: ``unsigned *p = reinterpret_cast<unsigned *>(void_ptr)``: a page's bytes seen as words.
A_VIEW_OF_RAW_MEMORY = r"""
unsigned first(void *destination, const void *source)
{
   unsigned *dst = reinterpret_cast<unsigned *>(destination);
   const unsigned *src = reinterpret_cast<const unsigned *>(source);
   dst[0] = src[0] + 1;
   return dst[0];
}
"""


def test_a_void_pointer_cast_to_numbers_is_a_view_of_the_bytes_it_stands_for() -> None:
    """``Pack(void *dst, const void *src, std::size_t count)`` takes a page's memory as two
    ``void *``s, and the cast makes the words of it: what is written through the cast is in
    the page itself, which is how a page is packed where it lies."""
    python = translate(A_VIEW_OF_RAW_MEMORY, "first.C")
    assert "dst = reinterpreted(destination, 'unsigned int')" in python
    assert "src = reinterpreted(source, 'unsigned int')" in python
    page = bytearray(4)
    packed = np.frombuffer(bytearray(4), dtype=np.uint8)
    page[:] = b"\x03\x02\x01\x00"
    assert run_source(A_VIEW_OF_RAW_MEMORY, "first.C", (packed, page)) == 0x00010204
    assert bytes(packed) == b"\x04\x02\x01\x00"  # the page itself was written, not a copy


def test_a_page_of_bytes_read_as_words_is_a_view_of_the_memory_it_came_from() -> None:
    """A page is a block of bytes; a cast to numbers is the same memory read at that width,
    and a store through it is a store into the page - which a copy would not be."""
    raw = bytearray(range(8))
    words = reinterpreted(raw, "unsigned short")
    assert list(words) == [0x0100, 0x0302, 0x0504, 0x0706]
    words[0] = 0
    assert raw[0] == 0 and raw[1] == 0
    assert list(reinterpreted(bytes(range(4)), "unsigned int")) == [0x03020100]


#: ``sizeof`` of a type the translator knows, written where a template's argument goes.
A_WIDTH_WRITTEN_AS_A_SIZE = r"""
#include <cstddef>
template <std::size_t N> int width() { return int(N); }
template <typename T> int of() { return width<sizeof(T)>(); }
int four() { return of<int>(); }
"""


def test_a_size_of_a_known_type_fixes_the_instance_a_call_names() -> None:
    """C++ folds ``sizeof(T)`` before it chooses the instance ``width<sizeof(T)>`` is, so the
    call is of ``width<4>`` and not a dispatch the run makes: the width is then a number a
    body may be written for, which is what lets a type be named through it."""
    python = translate(A_WIDTH_WRITTEN_AS_A_SIZE, "four.C")
    assert "def width__4():" in python
    assert "return width__4()" in python
    assert run_source(A_WIDTH_WRITTEN_AS_A_SIZE, "four.C") == 4


#: ``long`` stored into an ``int``: C++ keeps the low bits, as a narrower column does.
A_NARROWING_STORE = r"""
#include <cstdint>
std::int32_t keep(std::int32_t *dst, const std::int64_t *src)
{
   dst[0] = src[0];
   return dst[0];
}
"""


def test_a_wider_number_stored_in_a_narrower_one_keeps_its_low_bits() -> None:
    """``RColumnElement.hxx`` packs a ``long`` column into an ``int`` one value by value, and
    C++ truncates what does not fit; a NumPy array of that width refuses the store instead,
    so the translation makes the conversion C++ makes."""
    python = translate(A_NARROWING_STORE, "keep.C")
    assert "dst[0] = i32(src[0])" in python
    dst = np.zeros(1, dtype=np.int32)
    src = np.array([0x0302010003020100], dtype=np.int64)
    assert run_source(A_NARROWING_STORE, "keep.C", (dst, src)) == 0x03020100


#: A member alias of a class template the library answers for, by the instance's arguments.
WORDED = Dialect(
    name="worded",
    host="WORDED",
    host_object=HostNamespace(lambda: types.SimpleNamespace()),
    member_types=lambda name, args: (
        {"value_type": CType("unsigned short")}
        if name == "Worded" and [getattr(arg, "value", arg) for arg in args] == [2]
        else None
    ),
)

A_LIBRARY_MEMBER_ALIAS = r"""
void f(void *p)
{
   Worded<2>::value_type *words = reinterpret_cast<Worded<2>::value_type *>(p);
   words[0] = 7;
}
"""


def test_a_member_alias_of_a_library_class_is_the_type_the_instance_names() -> None:
    """``RByteSwap<2>::value_type`` is a word of two bytes once the instance fixes the width,
    and nothing the program writes says so: the library answers with
    :attr:`Dialect.member_types`, which is what makes the cast a view at that width rather
    than a name the translator cannot place."""
    python = translate(A_LIBRARY_MEMBER_ALIAS, "alias.C", dialect=WORDED)
    assert "words = reinterpreted(p, 'unsigned short')" in python


@pytest.mark.parametrize(
    ("width", "kind"),
    [(1, "unsigned char"), (2, "unsigned short"), (4, "unsigned int"), (8, "unsigned long long")],
)
def test_a_word_of_every_width_a_column_has_is_read_from_its_bytes(width: int, kind: str) -> None:
    """``Byteswap.hxx`` has a word for each width a column stores in, and a page read at one of
    them is that many words, whatever the bytes hold."""
    raw = bytearray(range(width * 2))
    words = reinterpreted(raw, kind)
    assert len(words) == 2
    assert int(words[0]) == int.from_bytes(bytes(raw[:width]), "little")


#: A page packed where it lies: a ``char *`` over memory the translator was handed.
A_PAGE_PACKED_IN_PLACE = r"""
void halves(void *destination, int n)
{
   char *bytes = reinterpret_cast<char *>(destination);
   for (int i = 0; i < n; ++i) { bytes[i] = i; }
}
"""


def test_a_page_handed_to_the_translation_is_written_through_where_it_lies() -> None:
    """``RColumnElement::Pack(void *dst, ...)`` packs into the memory its caller allocated -
    a page sink's buffer, which here is a ``bytearray`` - so a character stored through the
    cast is a byte of that buffer, not a copy of it."""
    page = bytearray(3)
    run_source(A_PAGE_PACKED_IN_PLACE, "halves.C", (page, 3))
    assert bytes(page) == b"\x00\x01\x02"


#: ``((char *)&v)[b]``: the bytes of a number, walked as a split column is packed from it.
A_VALUE_WALKED_BYTE_BY_BYTE = r"""
template <typename T> void split(void *destination, const T *source, int count)
{
   char *bytes = reinterpret_cast<char *>(destination);
   for (int i = 0; i < count; ++i) {
      T value = source[i];
      for (int b = 0; b < int(sizeof(T)); ++b) {
         bytes[b * count + i] = reinterpret_cast<char *>(&value)[b];
      }
   }
}
void halves(void *destination, const double *source, int count)
{
   split<double>(destination, source, count);
}
"""


def test_the_bytes_of_a_number_in_a_cell_are_the_memory_it_is_stored_in() -> None:
    """A split column is written by walking each value's own bytes - what ``CastSplitPack``
    does through ``reinterpret_cast<char *>(&val)[b]`` - so the address of a value is its
    bytes at the width its type gives, read and written both."""
    from pycxx.std.cells import Cell, byte_of
    from pycxx.std.strings import char_at

    double = Cell(0.1, "double")
    raw = np.float64(0.1).tobytes()
    assert [byte_of(double, i) for i in range(8)] == list(raw)
    assert [char_at(double, i) for i in range(8)] == list(raw)
    word = Cell(0x0102, "unsigned short")
    assert [char_at(word, i) for i in range(2)] == [0x02, 0x01]

    page = bytearray(16)
    source = np.array([0.1, 0.2], dtype=np.float64)
    run_source(A_VALUE_WALKED_BYTE_BY_BYTE, "halves.C", (page, source, 2))
    first, second = source.tobytes()[:8], source.tobytes()[8:]
    split = b"".join(bytes([first[b], second[b]]) for b in range(8))
    assert bytes(page) == split  # every first byte of the pair, then every second


def test_a_one_byte_type_walks_its_only_byte_with_the_signedness_it_was_declared_with() -> None:
    """``((char *)&v)[0]`` of a one-byte value is the value, which C reads signed or
    unsigned as the type was declared: an ``int8_t``'s ``0x80`` is -128 and a ``uint8_t``'s
    is 128 - a ``shared_ptr<std::int8_t>`` deref says which, so the byte must."""
    from pycxx.std.cells import Cell, byte_of
    from pycxx.std.strings import char_at

    assert byte_of(Cell(-128, "std::int8_t"), 0) == -128
    assert char_at(Cell(-128, "std::int8_t"), 0) == -128
    assert byte_of(Cell(128, "std::uint8_t"), 0) == 128
    assert char_at(Cell(128, "std::uint8_t"), 0) == 128
    # A wider type's bytes are raw, whatever its own signedness - it is the byte's place
    # in memory that is walked, not the value.
    assert [byte_of(Cell(-2, "short"), i) for i in range(2)] == [0xFE, 0xFF]
