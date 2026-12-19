"""The engine answers for the platform it is told to: 16-, 32- and 64-bit ones.

The reference platform - LP64, macOS on ARM64 - is what every other test in
this suite answers for, so the first thing checked here is that the platform
model changed none of its numbers. Each other model is then checked for the
widths and spellings that make it what it is: ``long`` 32 bits on ILP32, LLP64
and ILP16; a 16-bit ``int`` on ILP16; ``size_t`` the pointer's width; the
standard library's pointer-shaped classes scaled with the word; and the
numeric limits - maxima, ``char``'s signedness, ``wchar_t``'s width - that
follow the model, not the host machine. A translated program's own numbers are
asserted last, per platform, by translating a program that checks them itself
and running it.
"""

from __future__ import annotations

import pytest

import pycxx
from pycxx.ctype import CType
from pycxx.limits import limit_text
from pycxx.platform import MODELS, activate, active


@pytest.fixture(autouse=True)
def _reference_platform():
    """Answer for the reference platform again after each test, whatever it switched to."""
    yield
    activate("lp64")


def test_the_reference_platform_answers_what_it_always_did():
    """LP64 is the platform every number elsewhere in this suite was measured on."""
    activate("lp64")
    assert pycxx.ctype.INTEGRAL["long"] == 64
    assert pycxx.ctype.INTEGRAL["int"] == 32
    assert pycxx.ctype.INTEGRAL["wchar_t"] == 32
    assert pycxx.sizes.POINTER == (8, 8)
    assert pycxx.ctype.SIZES["long double"] == 8
    assert pycxx.ctype.STD_TYPEDEFS["size_t"] == "unsigned long"
    assert pycxx.ctype.STD_TYPEDEFS["int64_t"] == "long"
    assert pycxx.ctype.STD_TYPEDEFS["off_t"] == "long"
    assert limit_text(CType("long"), "max") == "9223372036854775807"
    assert limit_text(CType("char"), "min") == "-128"
    assert limit_text(CType("size_t"), "max") == "18446744073709551615"
    assert pycxx.sizes.STANDARD["std::string"] == (24, 8)
    assert pycxx.sizes.STANDARD["std::unordered_map"] == (40, 8)
    assert pycxx.sizes.STANDARD["std::deque"] == (48, 8)
    assert pycxx.sizes.STANDARD["std::function"] == (32, 8)
    assert pycxx.sizes.TAGGED["std::variant"] == (4, 4)


def test_the_reference_platform_translates_as_it_always_did():
    """A program of the reference platform's numbers runs as it did before the model."""
    activate("lp64")
    _assert_translated(8, 8, 24, 2**63 - 1, 2**64 - 1)


def test_a_32_bit_unix_sizes_long_and_the_pointer_at_four_bytes():
    """ILP32: ``long``, ``int`` and the pointer 32 bits; the library's classes shrink."""
    activate("ilp32")
    assert active() is MODELS["ilp32"]
    assert pycxx.ctype.SIZES["long"] == 4
    assert pycxx.sizes.POINTER == (4, 4)
    assert pycxx.ctype.STD_TYPEDEFS["size_t"] == "unsigned int"
    assert pycxx.ctype.STD_TYPEDEFS["int64_t"] == "long long"
    assert limit_text(CType("long"), "max") == "2147483647"
    assert limit_text(CType("size_t"), "max") == "4294967295"
    assert limit_text(CType("char"), "min") == "-128"
    assert pycxx.sizes.STANDARD["std::string"] == (12, 4)
    assert pycxx.sizes.STANDARD["std::shared_ptr"] == (8, 4)
    assert pycxx.sizes.STANDARD["std::unordered_map"] == (20, 4)
    assert pycxx.sizes.STANDARD["std::deque"] == (24, 4)
    _assert_translated(4, 4, 12, 2**31 - 1, 2**32 - 1)


def test_a_16_bit_machine_sizes_int_and_the_pointer_at_two_bytes():
    """ILP16: a 16-bit ``int`` and pointer, a 32-bit ``long``, an unsigned ``char``."""
    activate("ilp16")
    assert active() is MODELS["ilp16"]
    assert pycxx.ctype.SIZES["int"] == 2
    assert pycxx.ctype.SIZES["long"] == 4
    assert pycxx.sizes.POINTER == (2, 2)
    assert pycxx.ctype.STD_TYPEDEFS["size_t"] == "unsigned int"
    assert pycxx.ctype.STD_TYPEDEFS["int32_t"] == "long"
    assert pycxx.ctype.STD_TYPEDEFS["int64_t"] == "long long"
    assert limit_text(CType("long"), "max") == "2147483647"
    assert limit_text(CType("int"), "max") == "32767"
    assert limit_text(CType("size_t"), "max") == "65535"
    assert limit_text(CType("char"), "min") == "0"
    assert limit_text(CType("wchar_t"), "digits") == "15"
    assert pycxx.sizes.STANDARD["std::string"] == (6, 2)
    assert pycxx.sizes.STANDARD["std::shared_ptr"] == (4, 2)
    assert pycxx.sizes.TAGGED["std::variant"] == (2, 2)
    _assert_translated(4, 2, 6, 2**31 - 1, 2**16 - 1)


def test_windows_64_keeps_a_32_bit_long_but_its_64_bit_size_t():
    """LLP64: the pointer 64 bits and ``long`` 32, so ``size_t`` is ``unsigned long long``."""
    activate("llp64")
    assert active() is MODELS["llp64"]
    assert pycxx.ctype.SIZES["long"] == 4
    assert pycxx.sizes.POINTER == (8, 8)
    assert pycxx.ctype.STD_TYPEDEFS["size_t"] == "unsigned long long"
    assert pycxx.ctype.STD_TYPEDEFS["int64_t"] == "long long"
    assert pycxx.ctype.STD_TYPEDEFS["time_t"] == "long long"
    assert limit_text(CType("long"), "max") == "2147483647"
    assert limit_text(CType("size_t"), "max") == "18446744073709551615"
    assert limit_text(CType("char"), "min") == "0"
    assert limit_text(CType("wchar_t"), "digits") == "15"
    assert pycxx.sizes.STANDARD["std::string"] == (24, 8)
    assert pycxx.sizes.STANDARD["std::shared_ptr"] == (16, 8)
    _assert_translated(4, 8, 24, 2**31 - 1, 2**64 - 1)


def test_a_switched_from_platform_leaves_nothing_of_it_behind():
    """Switching back and forth answers for each platform asked, with nothing stale."""
    for name in ("lp64", "ilp32", "ilp16", "llp64", "lp64", "ilp16", "lp64"):
        activate(name)
        assert pycxx.sizes.POINTER == (MODELS[name].pointer_bits // 8,) * 2
        assert pycxx.ctype.INTEGRAL["long"] == MODELS[name].long_bits
        assert pycxx.ctype.STD_TYPEDEFS["size_t"] == {
            "lp64": "unsigned long",
            "ilp32": "unsigned int",
            "ilp16": "unsigned int",
            "llp64": "unsigned long long",
        }[name]
        assert pycxx.sizes.STANDARD["std::string"][0] == 3 * MODELS[name].pointer_bits // 8
        assert limit_text(CType("long"), "max") == repr(2 ** (MODELS[name].long_bits - 1) - 1)


def _assert_translated(long: int, pointer: int, string: int, longmax: int, sizemax: int) -> None:
    """A translated program that checks its own platform's numbers runs and agrees."""
    source = f"""
    #include <limits>
    #include <string>
    int main() {{
        static_assert(sizeof(long) == {long}, "long");
        static_assert(sizeof(void*) == {pointer}, "pointer");
        static_assert(sizeof(std::string) == {string}, "string");
        if (std::numeric_limits<long>::max() != {longmax}L) return 1;
        if (std::numeric_limits<size_t>::max() != {sizemax}ULL) return 2;
        return 0;
    }}
    """
    emitted = pycxx.translate(source, "platform_probe.cpp")
    namespace: dict = {}
    exec(compile(emitted, "platform_probe.py", "exec"), namespace)
    assert namespace["main"]() == 0
