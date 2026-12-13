"""Use a real shared library. Mangled names, layout and overload choice belong to the compiler."""

from __future__ import annotations

import ctypes as ct
import gc
import shutil
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from pycxx.native import CompilationError, Dictionary, Session, pointer

pytest.importorskip("clang.cindex")
pytestmark = pytest.mark.skipif(not shutil.which("clang++"), reason="requires clang++")

#: Keep the implementations in a separate binary so a translation alone cannot pass.
HEADER = """
#pragma once
namespace testlib {
    struct Base { int n; };
    struct Counter : Base {
        explicit Counter(int n);
        int add(int x);
        int add(double x) const;
        int &value() {return n;}
        const Counter &view() const {return *this;}
        Base &base() {return *this;}
        static int instances();
        ~Counter();
    };
    int pick(int);
    int pick(double);
    int read(const Base *);
    int read(const Counter *);
    Counter *same(Counter *);
    int fail();
    void scale(int &x, int *y);
    template<class... T> auto sum(T... args) { return (args + ...); }
    template<typename T, int N> struct Box {
        T a;
        T get() const {return N*a;}
    };
}
"""
SOURCE = """
#include "api.hpp"
#include <stdexcept>
namespace testlib {
    int alive = 0;
    Counter::Counter(int i) : Base{i} { ++alive; }
    Counter::~Counter(){ --alive; }
    int Counter::instances() {return alive;}
    int Counter::add(int x){return n+=x;}
    int Counter::add(double x) const {return int(n+x*10);}
    int pick(int){return 1;}
    int pick(double){return 2;}
    int read(const Base *p){return p->n;}
    int read(const Counter *p){return p ? p->n + 10 : -1;}
    Counter *same(Counter *p){return p;}
    int fail(){throw std::domain_error("bad sample");}
    void scale(int &x, int *y){x*=2; *y*=3;}
}
"""


@pytest.fixture(scope="module")
def native(tmp_path_factory: pytest.TempPathFactory) -> Session:
    folder = tmp_path_factory.mktemp("native with spaces")
    header, source = folder / "api.hpp", folder / "api.cpp"
    library = folder / ("libapi.dylib" if sys.platform == "darwin" else "libapi.so")
    header.write_text(HEADER)
    source.write_text(SOURCE)
    subprocess.run(
        ["clang++", "-std=c++20", "-shared", "-fPIC", str(source), "-o", str(library)], check=True
    )
    built = Dictionary.generate(header, library)
    path = folder / "api.json"
    built.write(path)
    session = Session()
    assert session.register(path) == session.register(built)
    return session


def test_the_dictionary_preserves_access_signatures_and_layout(native: Session) -> None:
    assert dir(native.gbl) == ["testlib"]
    assert "Counter" in dir(native.gbl.testlib)
    assert [d.spelling for d in native.describe("testlib::Counter::add")] == [
        "int (int)",
        "int (double) const",
    ]
    record, field = native.describe("testlib::Base")
    assert record.size == ct.sizeof(ct.c_int)
    assert field.offset_bits == 0 and field.access == "public"
    assert native.describe("testlib::Counter::instances")[0].static
    assert native.describe("testlib::Counter")[1].kind == "cxx_base_specifier"
    with pytest.raises(AttributeError):
        native.gbl.testlib.absent()


def test_calls_link_the_binary_and_keep_borrowed_subobjects_alive(native: Session) -> None:
    lib = native.gbl.testlib
    obj = lib.Counter(4)
    assert lib.Counter.instances() == 1
    assert obj.add(1) == 5 and obj.view().add(1.5) == 20
    # On a mutable receiver, one candidate wins on the receiver and one on the argument.
    with pytest.raises(CompilationError, match="ambiguous"):
        obj.add(1.5)
    alias = obj.base()
    alias.n = 12
    assert obj.value() == 12 and obj.n == 12
    assert lib.same(pointer(obj)).contents.value() == 12
    with pytest.raises(ReferenceError, match="null"):
        _ = lib.same(None).contents
    with pytest.raises(AttributeError):
        _ = obj.not_declared
    other = Session()
    other.declare("int test(int);")
    with pytest.raises(TypeError, match="sessions"):
        other.gbl.test(obj)
    assert lib.read(pointer(obj)) == 22 and lib.read(pointer(alias)) == 12
    assert lib.same(pointer(obj)).address == obj.address
    assert not lib.same(None)
    ref = weakref.ref(obj)
    del obj
    gc.collect()
    assert ref() is not None and alias.n == 12
    del alias
    gc.collect()
    assert ref() is None and lib.Counter.instances() == 0


def test_pointer_references_and_exceptions_cross_the_native_boundary(native: Session) -> None:
    lib = native.gbl.testlib
    first, second = ct.c_int(4), ct.c_int(5)
    assert lib.scale(first, ct.pointer(second)) is None
    assert (first.value, second.value) == (8, 15)
    array = np.array([2, 3, 5], dtype=np.int32)
    lib.scale(second, array)
    assert array.tolist() == [6, 3, 5]
    with pytest.raises(TypeError, match="contiguous"):
        lib.scale(first, array[::2])
    with pytest.raises(RuntimeError, match="bad sample"):
        lib.fail()
    with pytest.raises(CompilationError, match="ambiguous"):
        lib.read(None)
    with pytest.raises(OverflowError):
        lib.pick(2**65)
    with pytest.raises(TypeError, match="conversion"):
        lib.pick(object())


def test_the_compiler_instantiates_packs_and_non_type_parameters(native: Session) -> None:
    lib = native.gbl.testlib
    assert lib.sum(2, 3, 4.5) == 9.5
    assert lib.sum[float, int](2, 3) == 5.0
    box = lib.Box["int", 3](7)
    assert box.get() == 21
    box.a = 8
    assert box.a == 8 and box.get() == 24
    with pytest.raises(ValueError, match="template argument"):
        lib.Box["int;", 4](1)


def test_overloads_are_cached_by_type_across_threads(native: Session) -> None:
    lib = native.gbl.testlib
    before = len(native._calls)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lib.pick, [3, 2.0, 5, 9.0])) == [1, 2, 1, 2]
    assert len(native._calls) == before + 2


def test_header_only_calls_return_strings_and_respect_constraints() -> None:
    session = Session()
    session.declare("""
    #include <string>
    #include <concepts>
    template<std::integral T> bool even(T x){return x%2==0;}
    std::string greeting(const char *x){return std::string(x) + std::string("\\0!", 2);}
    unsigned long long identity(unsigned long long x){return x;}
    """)
    assert session.gbl.even(4) is True
    with pytest.raises(CompilationError, match="constraint"):
        session.gbl.even(4.0)
    assert session.gbl.greeting("hello") == "hello\0!"
    assert session.gbl.identity(2**64 - 1) == 2**64 - 1
    assert session.gbl.identity(2**36) == 2**36


def test_metadata_can_be_inspected_without_loading_and_stale_headers_are_refused(
    tmp_path: Path,
) -> None:
    session = Session()
    header = tmp_path / "x.hpp"
    header.write_text("int once(int);")
    item = session.include(header)
    assert item.describe("once")[0].spelling == "int (int)"
    with pytest.raises(ValueError, match="already declares"):
        session.declare("int once(double);")
    header.write_text("int twice(int);")
    with pytest.raises(ValueError, match="Regenerate"):
        session.gbl.once(1)
    with pytest.raises(SyntaxError):
        session.declare("struct invalid {")
    header.write_text("{}")
    with pytest.raises(ValueError, match="format"):
        Dictionary.read(header)
