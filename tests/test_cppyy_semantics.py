"""Tests for C++ translator semantics added in v2.8.0.post6."""

from __future__ import annotations

import pytest

from pycxx.execute import run_source
from pycxx.std.strings import calloc, cstr, free, malloc, strlen
from pycxx.translation import translation


def test_out_of_line_methods_keep_class_member_names_over_std_algorithms() -> None:
    src = """
    #include <algorithm>
    class Counter {
    public:
        Counter();
        static int getCount();
        static int count;
    };
    int Counter::count = 0;
    Counter::Counter() { count++; }
    int Counter::getCount() { return count; }
    """
    ns = run_source(src, "<counter.cxx>", call=False, kept=False)
    Counter = ns["Counter"]
    assert Counter.getCount() == 0
    Counter()
    assert Counter.getCount() == 1


def test_namespace_qualified_smart_pointer_typedef_constructs_cell() -> None:
    src = """
    #include <memory>
    namespace ns {
    struct Item { int v = 7; };
    typedef std::shared_ptr<Item> ItemPtr;
    ItemPtr ptr = ItemPtr(new Item());
    }
    """
    tr = translation(src, "<smart.cxx>")
    assert "CXX.ns" not in tr.python
    ns = run_source(src, "<smart.cxx>", call=False, kept=False)
    assert ns["ptr"].v == 7


def test_function_signature_and_pointer_written_types_are_preserved() -> None:
    src = """
    #include <functional>
    #include <vector>
    struct Foo {};
    typedef Foo* (*maker_t)(int, const Foo*);
    struct Holder {
        std::vector<std::function<float(int, const Foo*)>> funcs;
        maker_t maker;
    };
    """
    tr = translation(src, "<fn.cxx>")
    assert "std::function<float(int,const Foo*)>" in tr.python
    assert "Foo*(*)(int,const Foo*)" in tr.python


def test_conversion_operator_char_star_and_comma_operator_map_to_python() -> None:
    src = """
    struct Text {
        const char* s = "hello";
        operator const char*() { return s; }
        int operator,(int x) { return x + 1; }
    };
    """
    ns = run_source(src, "<ops.cxx>", call=False, kept=False)
    obj = ns["Text"]()
    assert str(obj) == "hello"
    assert obj.__comma__(41) == 42


def test_static_overloaded_methods_and_kwargs_and_int32_overflow() -> None:
    src = """
    struct Calc {
        static int add(int a) { return a + 1; }
        static int add(int a, int b) { return a + b; }
    };
    """
    ns = run_source(src, "<calc.cxx>", call=False, kept=False)
    Calc = ns["Calc"]
    inst = Calc()
    assert inst.add(5) == 6
    assert Calc.add(a=3, b=4) == 7
    assert Calc.add(2**31 - 1) == -(2**31)
    with pytest.raises(TypeError):
        Calc.add(1.5)
    with pytest.raises(TypeError):
        Calc.add(2**31)


def test_explicit_destruct_guards_subsequent_access_with_reference_error() -> None:
    src = """
    struct Box {
        int v = 9;
        int get() { return v; }
    };
    """
    ns = run_source(src, "<box.cxx>", call=False, kept=False)
    box = ns["Box"]()
    assert box.get() == 9
    box.__destruct__()
    with pytest.raises(ReferenceError):
        box.get()


def test_virtual_operator_eq_falls_back_to_base_for_derived_vs_base() -> None:
    src = """
    struct Base {
        int v;
        Base(int x) : v(x) {}
        virtual bool operator==(const Base& o) { return v == o.v; }
    };
    struct Derived : public Base {
        Derived(int x) : Base(x) {}
        virtual bool operator==(const Derived& o) { return v != o.v; }
    };
    """
    ns = run_source(src, "<eq.cxx>", call=False, kept=False)
    b1, d1, d2 = ns["Base"](1), ns["Derived"](1), ns["Derived"](2)
    assert b1 == d1
    assert d1 == b1
    assert not (d1 == d1)
    assert d1 == d2


def test_reference_returning_call_and_index_operators_bridge_getitem_and_setitem() -> None:
    src = """
    struct Mat {
        int val = 42;
        int& operator()(int i, int j) { return val; }
        int& operator[](int i) { return val; }
    };
    struct CallOnly {
        int val = 10;
        int& operator()(int i, int j) { return val; }
    };
    """
    ns = run_source(src, "<mat.cxx>", call=False, kept=False)
    m = ns["Mat"]()
    assert m[1, 2] == 42
    m[1, 2] = 7
    assert m[0] == 7
    m[0] = 99
    assert m(1, 2) == 99
    c = ns["CallOnly"]()
    assert c[1, 2] == 10
    c[1, 2] = 55
    assert c.val == 55


def test_non_associative_reverse_operator_raises_not_implemented_on_forward_call() -> None:
    src = """
    struct ROnly {
        int x;
        ROnly(int v) : x(v) {}
    };
    int operator+(int n, ROnly& r) { return n + r.x; }
    """
    ns = run_source(src, "<radd.cxx>", call=False, kept=False)
    r = ns["ROnly"](5)
    assert 3 + r == 8
    with pytest.raises(NotImplementedError):
        _ = r + 3


def test_cast_unary_plus_lambda_decay_and_cstr_malloc_helpers() -> None:
    src = """
    typedef void* fn_t;
    fn_t get_fn() {
        return (fn_t)+[](int x) { return x * 2; };
    }
    """
    ns = run_source(src, "<lam.cxx>", call=False, kept=True)
    fn = ns["get_fn"]()
    assert fn(21) == 42
    assert ns["get_fn"].__cpp_return__ == "void*"
    assert cstr("54\x00extra") == "54"
    assert cstr(1.5) == "1.5"
    with pytest.raises(TypeError):
        strlen(1.5)
    buf = malloc(8)
    assert len(buf) == 8
    assert len(calloc(2, 4)) == 8
    free(buf)
