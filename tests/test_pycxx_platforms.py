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


def test_a_vector_stores_its_elements_at_the_platforms_width():
    """A container's storage follows the platform: a 32-bit ``long`` wraps a wider store."""
    source = ("#include <vector>\n"
              "int main() { std::vector<long> v; v.push_back(3000000000);"
              " return v[0] == W ? 0 : 1; }\n")
    for name, _width, wrapped in [("lp64", 64, 3000000000), ("ilp32", 32, 3000000000 - 2**32),
                                 ("ilp16", 32, 3000000000 - 2**32),
                                 ("llp64", 32, 3000000000 - 2**32)]:
        activate(name)
        from pycxx.std import containers

        assert containers.NUMBERS["long"] == f"int{MODELS[name].long_bits}"
        _assert_runs(source.replace("W", str(wrapped)))


def test_bytes_reinterpreted_are_the_platforms_numbers():
    """``reinterpret_cast<T*>`` reads a block of bytes as this platform's ``T`` - a
    16-bit platform's ``long`` is 32 bits and its ``int`` 16, so the same bytes read
    differently than a 64-bit platform's."""
    source = ("#include <vector>\n"
              "int main() { std::vector<char> pool(64, 1);"
              " long* as_long = reinterpret_cast<long*>(pool.data());"
              " int* as_int = reinterpret_cast<int*>(pool.data());"
              " return as_long[0] == LW && as_int[0] == IW ? 0 : 1; }\n")
    ones = {"lp64": ("0x" + "01" * 8, "0x" + "01" * 4),
            "llp64": ("0x" + "01" * 4, "0x" + "01" * 4),
            "ilp32": ("0x" + "01" * 4, "0x" + "01" * 4),
            "ilp16": ("0x" + "01" * 4, "0x0101")}
    for name, (long, one) in ones.items():
        activate(name)
        _assert_runs(source.replace("LW", str(int(long, 16))).replace("IW", str(int(one, 16))))


def test_a_strings_npos_is_the_platforms_size_t():
    """``std::string::npos`` is ``size_t``'s maximum, and its arithmetic wraps at the word."""
    source = ('#include <string>\n'
              'int main() { return std::string::npos == W && std::string::npos + 1 == 0'
              ' ? 0 : 1; }\n')
    for name in ("lp64", "ilp32", "ilp16", "llp64"):
        activate(name)
        from pycxx.std import strings

        assert strings.npos == 2**MODELS[name].pointer_bits - 1
        _assert_runs(source.replace("W", str(2**MODELS[name].pointer_bits - 1)))


def test_a_translation_kept_under_one_platform_loads_for_no_other():
    """The cache files a translation under the platform it answered for: one folded under
    a 64-bit platform is never loaded for a 32-bit one, however alike the program."""
    import os
    import tempfile

    from pycxx import cache

    activate("lp64")
    where = tempfile.mkdtemp() + "/platform_cache_probe.cpp"
    source = ('#include <limits>\n'
              'int main() { return std::numeric_limits<long>::max() == 9223372036854775807L'
              ' ? 0 : 1; }\n')
    os.environ[cache.ENVIRONMENT] = tempfile.mkdtemp()
    made = pycxx.translation(source, where, [], None)
    cache.save(source, where, made, None)
    assert cache.load(source, where, None) is not None
    activate("ilp32")
    assert cache.load(source, where, None) is None
    activate("lp64")
    assert cache.load(source, where, None) is not None


def _assert_runs(source: str) -> None:
    """A translated program that checks its own platform's numbers runs and agrees."""
    emitted = pycxx.translate(source, "platform_probe.cpp")
    namespace: dict = {}
    exec(compile(emitted, "platform_probe.py", "exec"), namespace)
    assert namespace["main"]() == 0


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
    _assert_runs(source)
