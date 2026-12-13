"""Cross the native ABI in both directions and reuse a compiled dictionary without a compiler."""

from __future__ import annotations

import ctypes as ct
import gc
import shutil
import sys
import weakref
from pathlib import Path

import pytest

from pycxx.native import Dictionary, Session, pointer

pytest.importorskip("clang.cindex")
pytestmark = pytest.mark.skipif(not shutil.which("clang++"), reason="requires clang++")


def test_cpp_calls_python_through_a_virtual_base_and_preserves_exceptions() -> None:
    session = Session()
    session.declare("""
    namespace app {
    struct Base {
        int n;
        Base(int x): n(x) {}
        virtual ~Base() = default;
        virtual double scale(double x) const { return n * x; }
        virtual void report(int i) = 0;
    };
    struct Service: Base { using Base::Base; };
    int run(Base &b, int x) { b.report(x); return int(b.scale(x)); }
    }
    """)
    app = session.gbl.app

    class Worker(app.Service):
        def scale(self, x):
            return super().scale(x) + self.delta

        def report(self, i):
            self.last = i
            if i < 0:
                raise ValueError("negative sample")

    first, second = Worker(2), Worker(3)
    first.delta, second.delta = 1, 4
    assert app.run(first, 4) == 9 and first.last == 4
    assert app.run(second, 3) == 13 and second.last == 3
    with pytest.raises(ValueError, match="negative sample"):
        app.run(first, -1)
    assert app.run(first, 6) == 13
    alias = pointer(second)
    ref = weakref.ref(second)
    del second
    gc.collect()
    assert ref() is not None and app.run(alias.contents, 2) == 10
    del alias
    gc.collect()
    assert ref() is None

    class Missing(app.Base):
        pass

    with pytest.raises(TypeError, match="report"):
        Missing(1)


def test_stl_conversion_uses_the_declared_element_types_and_reuses_call_sites() -> None:
    session = Session()
    session.declare("""
    #include <map>
    #include <set>
    #include <array>
    #include <vector>
    #include <string>
    using Table = std::map<std::string, std::vector<int>>;
    Table echo(const Table &items) { return items; }
    std::set<int> unique(std::set<int> x) { return x; }
    std::array<int, 2> fixed(std::array<int, 2> x) {return x;}
    std::pair<int, std::string> product(std::pair<int, std::string> x) {return x;}
    std::vector<double> twice(std::vector<double> x) {
        for(auto &v: x) v *= 2;
        return x;
    }
    """)
    ns = session.gbl
    data = {"a\0b": [3, 9], "also": []}
    assert ns.echo(data) == data and ns.echo({}) == {}
    assert len(session._calls) == 1
    with pytest.raises(RuntimeError, match="STL element"):
        ns.echo({"a": [3.5]})
    with pytest.raises(RuntimeError, match="STL element"):
        ns.echo({"a": [2**40]})
    assert ns.unique({1, 2}) == {1, 2}
    assert ns.fixed([3, 5]) == (3, 5)
    with pytest.raises(RuntimeError, match="number of elements"):
        ns.fixed([3])
    assert ns.product((3, "café")) == (3, "café")
    assert ns.twice([2, 2.5]) == [4.0, 5.0]


def test_compiler_resolves_operators_and_explicit_overloads_and_describes_layout() -> None:
    session = Session()
    session.declare("""
    struct Number {
        int n;
        explicit operator bool() const {return n != 0;}
        operator int() const {return n;}
        int operator()(int x) const {return n*x;}
        int &operator[](int) {return n;}
        Number &operator+=(int x) {n+=x; return *this;}
        int operator-() const {return -n;}
        friend int operator+(int x, Number n) {return x+n.n;}
        bool operator==(const Number &) const = default;
        int pick(int) const {return 11;}
        int pick(double) {return 22;}
    };
    int choose(double) {return 1;}
    int choose(int) {return 2;}
    """)
    ns = session.gbl
    obj = ns.Number(3)
    assert "pick" in dir(obj)
    assert bool(obj) and not ns.Number(0) and int(obj) == 3 and float(obj) == 3.0
    assert ns.Number._cxx_size_ == obj._cxx_size_ == ct.sizeof(ct.c_int)
    assert session.describe("Number")[0].alignment == ct.alignment(ct.c_int)
    assert -obj == -3 and obj(2) == 6 and 4 + obj == 7
    obj[0] = 8
    assert obj[0] == 8
    obj += 5
    assert obj == ns.Number(13)
    assert obj.pick.__overload__("int", True)(4.0) == 11
    assert obj.pick.__overload__("double")(3) == 22
    assert ns.choose(2) == 2 and ns.choose.__overload__("double")(2) == 1
    with pytest.raises(LookupError):
        ns.choose.__overload__("char")
    assert session.evaluate("[] { Number n{6}; return n(7); }()") == 42


def test_a_compiled_dictionary_can_execute_without_the_source_or_compiler(tmp_path: Path) -> None:
    session = Session()
    header = tmp_path / "dictionary.hpp"
    header.write_text("struct Value { int n; int twice() const {return n*2;} };")
    item = session.include(header)
    assert session.gbl.Value(3).twice() == 6
    filename = "libdict.dylib" if sys.platform == "darwin" else "libdict.so"
    binary = session.compile_dictionary(item, tmp_path / filename)
    header.rename(tmp_path / "hidden.hpp")
    other = Session(compiler="missing-compiler")
    other.register(Dictionary.from_library(binary))
    assert other.describe("Value") == session.describe("Value")
    assert other.gbl.Value(7).twice() == 14

def test_runtime_type_information_recovers_a_derived_object_through_its_base() -> None:
    session = Session()
    session.declare("""
    namespace model {
        struct Base {virtual ~Base() = default;};
        struct Derived: Base {int value = 4;};
        struct Other: Base {};
        Base &as_base(Derived &obj) {return obj;}
    }
    """)
    model = session.gbl.model
    view = model.as_base(model.Derived())
    assert session.dynamic_type(view) == "model::Derived"
    assert session.dynamic_cast(model.Derived, view).contents.value == 4
    assert not session.dynamic_cast(model.Other, view)
