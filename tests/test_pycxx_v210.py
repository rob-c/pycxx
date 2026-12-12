"""Tests for ``pycxx`` 2.1.0 translator depth and STL additions."""

from __future__ import annotations

from pycxx import run_source
from pycxx.std.containers import std


def test_class_operator_new_delete_and_compound_operators(capsys) -> None:
    source = r"""
    #include <cstdio>
    struct Box {
        int v;
        Box(int x = 0) : v(x) {}
        void* operator new(unsigned long n) { return nullptr; }
        void operator delete(void* p) {}
        void* operator new[](unsigned long n) { return nullptr; }
        void operator delete[](void* p) {}
        Box& operator%=(int m) { v %= m; return *this; }
        Box& operator&=(int m) { v &= m; return *this; }
        Box& operator|=(int m) { v |= m; return *this; }
        Box& operator^=(int m) { v ^= m; return *this; }
        Box& operator<<=(int s) { v <<= s; return *this; }
        Box& operator>>=(int s) { v >>= s; return *this; }
        operator const char*() const { return "box"; }
    };
    int ops() {
        Box b(17);
        b %= 5;
        b <<= 2;
        b |= 1;
        b ^= 3;
        b &= 15;
        b >>= 1;
        printf("%d\n", b.v);
        return 0;
    }
    """
    run_source(source, "ops.C")
    assert capsys.readouterr().out.strip() == "5"


def test_typedef_enum_defined_in_place(capsys) -> None:
    source = r"""
    #include <cstdio>
    typedef enum { kZero = 0, kOne = 1, kTwo = 2 } Kind;
    typedef enum ColorTag { kRed = 10, kBlue = 20 } Color;
    int enums() {
        Kind k = kTwo;
        Color c = kBlue;
        printf("%d %d\n", (int)k, (int)c);
        return 0;
    }
    """
    run_source(source, "enums.C")
    assert capsys.readouterr().out.strip() == "2 20"


def test_function_try_block_catches_exception(capsys) -> None:
    source = r"""
    #include <cstdio>
    #include <stdexcept>
    int tryblock() try {
        throw std::runtime_error("boom");
        return 1;
    } catch (const std::exception& e) {
        printf("caught\n");
        return 0;
    }
    """
    run_source(source, "tryblock.C")
    assert capsys.readouterr().out.strip() == "caught"


def test_variadic_template_and_pack_expansion(capsys) -> None:
    source = r"""
    #include <cstdio>
    template<typename... Args>
    int count_args(Args... args) {
        return (int)sizeof...(args);
    }
    int variadic() {
        printf("%d %d\n", count_args(1, 2, 3), count_args());
        return 0;
    }
    """
    run_source(source, "variadic.C")
    assert capsys.readouterr().out.strip() == "3 0"


def test_member_function_pointer_and_function_typedef_declarators(capsys) -> None:
    source = r"""
    #include <cstdio>
    typedef void (funcval)(int);
    struct Holder {
        void (Holder::*table[3])(void);
    };
    template<class C, typename T, T (C::*Ptr)() const>
    struct MemFun {};
    int fp() {
        printf("ok\n");
        return 0;
    }
    """
    run_source(source, "fp.C")
    assert capsys.readouterr().out.strip() == "ok"


def test_string_begin_end_and_std_count_and_destruct(capsys) -> None:
    source = r"""
    #include <cstdio>
    #include <string>
    int str_iter() {
        std::string s = "hello";
        printf("%d %d %d\n", (int)s.begin(), (int)s.end(), (int)s.starts_with("he"));
        return 0;
    }
    """
    run_source(source, "str_iter.C")
    assert capsys.readouterr().out.strip() == "0 5 1"
    vec = std.vector["int"]([1, 2, 1, 3, 1])
    assert std.count(vec.begin(), vec.end(), 1) == 3
    vec.__destruct__()
    assert len(vec) == 0
    assert std.wstring("abc") == "abc"
    assert std.string_view("xyz") == "xyz"


def test_remainder_is_the_signed_distance_to_the_nearest_multiple(capsys) -> None:
    """C's ``remainder`` rounds the quotient to the nearest integer where ``fmod`` cuts it
    off, so an angle comes back between minus half a turn and half a turn."""
    source = r"""
    #include <cmath>
    #include <cstdio>
    int angles() {
        printf("%g %g %g\n", remainder(5., 3.), std::remainder(-4., 3.), fmod(5., 3.));
        printf("%d\n", std::isnan(remainder(1., 0.)));
        return 0;
    }
    """
    run_source(source, "angles.C")
    assert capsys.readouterr().out.split() == ["-1", "-1", "2", "1"]


def test_an_initializer_list_named_in_the_source_holds_what_its_braces_do(capsys) -> None:
    """``std::initializer_list<T *>{a, b}`` is how a macro loops over objects of two classes,
    where a bare braced list has no one type to deduce."""
    source = r"""
    #include <cstdio>
    #include <initializer_list>
    int total() {
        int sum = 0;
        for (auto each : std::initializer_list<int>{1, 2, 3}) sum = 10 * sum + each;
        std::initializer_list<double> held{0.5};
        for (double each : held) printf("%d %g\n", sum, each);
        return 0;
    }
    """
    run_source(source, "total.C")
    assert capsys.readouterr().out.split() == ["123", "0.5"]


def test_a_pointer_to_the_container_a_pair_holds_is_the_container(capsys) -> None:
    """``&table[i].second`` of a ``vector<pair<int, vector<double>>>`` points at the vector, so
    the pointer is indexed, asked its size and written through as the vector; the address of the
    pair's number is still a pointer to one variable."""
    source = r"""
    #include <cstdio>
    #include <map>
    #include <utility>
    #include <vector>
    typedef std::pair<int, std::vector<double>> Row;
    void show(const std::vector<double> *r = nullptr) {
        if (r) printf("%g %d\n", (*r)[1], (int)r->size());
        else printf("null\n");
    }
    int pairs() {
        std::vector<Row> table;
        table.push_back(std::make_pair(3, std::vector<double>{1., 2., 3.}));
        show(&table[0].second);
        show();
        Row own = table[0];
        std::vector<double> *held = &own.second;
        held->push_back(4.);
        (*held)[1] = 9.;
        show(&own.second);
        int *count = &own.first;
        *count = 7;
        std::map<int, std::pair<int, int>> counts;
        counts[2] = std::make_pair(1, 2);
        int *second = &counts[2].second;
        *second += 3;
        printf("%d %d\n", own.first, counts[2].second);
        return 0;
    }
    """
    run_source(source, "pairs.C")
    assert capsys.readouterr().out.splitlines() == ["2 3", "null", "9 4", "7 5"]
