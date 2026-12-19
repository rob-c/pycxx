"""Parameter packs expanded pattern by pattern, and template values inside types."""

from __future__ import annotations

import pytest

from pycxx import run_source
from pycxx.ctype import CType
from pycxx.errors import Refusal
from pycxx.std.cells import address_of, pointer_at
from pycxx.std.containers import std
from pycxx.substitute import member_of


def printed(source: str, capsys: pytest.CaptureFixture[str]) -> list[str]:
    run_source("#include <array>\n#include <cstdio>\n" + source, "packs.C")
    return capsys.readouterr().out.splitlines()


def test_a_pattern_is_written_out_for_each_argument_of_its_pack(capsys) -> None:
    source = """
    double twice(double x) { return 2 * x; }
    void show(double a, double b) { printf("%g %g\\n", a, b); }
    template <typename... Ts> void all(Ts... v) {
        show(v...); show(twice(v)...); show((int)(v + 1)...);
    }
    void packs() { all(1, 2.5); }
    """
    assert printed(source, capsys) == ["1 2.5", "2 5", "2 3"]


def test_two_packs_in_one_pattern_are_taken_side_by_side(capsys) -> None:
    source = """
    void show(double a, double b) { printf("%g %g\\n", a, b); }
    template <typename... Ts> struct Scaled {
        template <typename... Us> void by(Ts... a) { both(a...); }
        void both(Ts... a) { run(a...); }
        void run(Ts... a) { auto mine = [&](Ts... b) { show(a * b...); }; mine(a...); }
    };
    void packs() { Scaled<double, double> s; s.by(2.0, 3.0); }
    """
    assert printed(source, capsys) == ["4 9"]


def test_a_pack_of_types_is_counted_by_the_arguments_declared_with_it(capsys) -> None:
    source = """
    template <typename... Ts> int types(int first, Ts... values) {
        if (first) { return sizeof...(Ts); }
        return sizeof...(values);
    }
    void packs() { printf("%d %d %d\\n", types(1, 2, 'c'), types(0, 2.5), types(1)); }
    """
    assert printed(source, capsys) == ["2 1 0"]


def test_a_count_of_types_no_parameter_is_declared_with_is_refused() -> None:
    source = """
    template <typename... Ts> int none() { return sizeof...(Ts); }
    int f() { return none<int, double>(); }
    """
    with pytest.raises(Refusal, match="of a pack no parameter here is declared with"):
        run_source(source, "f.C")


def test_an_array_takes_each_argument_of_a_pack_in_its_braces(capsys) -> None:
    source = """
    struct Filler {
        template <typename... Ts> void Exec(unsigned slot, Ts... values) {
            std::array<double, sizeof...(Ts)> a{static_cast<double>(values)...};
            printf("%u %d %g %g\\n", slot, (int)a.size(), a[0], a[1]);
        }
    };
    void packs() { Filler f; f.Exec(3, 1.5, 2); f.Exec(4, 1.5f, 'a'); }
    """
    assert printed(source, capsys) == ["3 2 1.5 2", "4 2 1.5 97"]


def test_an_array_declared_without_a_size_is_not_given_that_of_an_unexpanded_pack() -> None:
    source = """
    template <typename... Ts> void f(Ts... v) { int s[] = {v...}; }
    void g() { f(1, 2); }
    """
    with pytest.raises(Refusal, match="with no size to give it"):
        run_source(source, "g.C")


def test_a_template_value_is_put_in_for_the_size_inside_a_type(capsys) -> None:
    source = """
    template <typename T, unsigned N> struct Grid {
        std::array<T, N> held;
        Grid(std::array<T, N> given) : held(given) {}
        int size() { return held.size(); }
    };
    void packs() { Grid<int, 4> g({1, 2, 3, 4}); printf("%d\\n", g.size()); }
    """
    assert printed(source, capsys) == ["4"]


def test_a_member_called_by_its_bare_name_changes_what_it_takes_by_reference(capsys) -> None:
    source = """
    #include <vector>
    template <typename T> class Total {
        std::vector<T> sums;
        void add(const T &x, T &sum) { sum = sum + x; }
    public:
        Total() { sums.resize(2, 0.); }
        void take(int at, T x) { add(x, sums[at]); }
        T whole() { T all = 0; for (int i = 0; i < 2; ++i) add(sums[i], all); return all; }
    };
    void packs() { Total<double> t; t.take(0, 1.5); t.take(1, 2); t.take(0, 1);
                   printf("%g\\n", t.whole()); }
    """
    assert printed(source, capsys) == ["4.5"]


def test_a_defaulted_constructor_is_one_to_choose_beside_the_written_ones(capsys) -> None:
    source = """
    struct Noisy {
        int x = 3;
        Noisy() = default;
        Noisy(const Noisy &o) : x(o.x) { printf("copied\\n"); }
        Noisy(int a) : x(a) {}
    };
    void packs() { Noisy a; Noisy b(a); Noisy c(7); printf("%d %d %d\\n", a.x, b.x, c.x); }
    """
    assert printed(source, capsys) == ["copied", "3 3 7"]


def test_a_vector_is_made_of_a_class_the_program_declared() -> None:
    made = run_source("struct Held { int x = 3; };", "held.C", call=False)["Held"]
    kind = std.vector[made]
    assert kind.value_type == "Held"
    held = kind()
    held.push_back(made())
    assert held[0].x == 3
    with pytest.raises(TypeError, match="object is not a type an STL container can hold"):
        std.vector[object]


def test_a_member_that_is_a_pointer_is_set_through_its_address(capsys) -> None:
    source = """
    struct Node { int x = 5; };
    struct Holder { Node *held = nullptr;
                    void give(Node **to, Node *one) { *to = one; }
                    void own(Node *one) { give(&held, one); } };
    void packs() { Node n; Holder h; printf("%d\\n", h.held == nullptr); h.own(&n);
                   printf("%d\\n", h.held->x); Holder k; k.give(&k.held, &n);
                   printf("%d\\n", k.held->x); }
    """
    assert printed(source, capsys) == ["1", "5", "5"]


def test_the_address_of_a_member_that_is_an_object_is_that_object(capsys) -> None:
    source = """
    struct Node { int x = 5; };
    struct Holder { Node held; };
    void packs() { Holder h; Node *one = &h.held; one->x = 7; printf("%d\\n", h.held.x); }
    """
    assert printed(source, capsys) == ["7"]


def test_a_member_type_reached_through_an_alias_is_the_type_it_stands_for(capsys) -> None:
    source = """
    #include <map>
    using namespace std;
    typedef map<int, double> Outer;
    struct Plain { int x; };
    typedef Plain *Pointer;
    void packs() {
        typedef map<unsigned long, size_t> Counter;
        typedef vector<int> Whole;
        typedef vector<string> Words;
        Counter counter;
        counter.insert(Counter::value_type(5, 1));
        counter.find(5)->second += 1;
        for (Counter::const_iterator i = counter.begin(); i != counter.end(); ++i)
            printf("%lu %zu\\n", i->first, i->second);
        Outer::mapped_type half = 0.5; Outer::key_type three = 3;
        Whole::value_type cut = Whole::value_type(2.9); Whole::size_type many{7};
        Words::value_type word("as made");
        printf("%g %d %d %lu %d %s\\n", half, three, cut, many, Whole::value_type{4}, word.c_str());
    }
    """
    assert printed(source, capsys) == ["5 2", "0.5 3 2 7 4 as made"]


def test_a_pointer_alias_has_no_member_types() -> None:
    assert member_of(CType("std::vector", [CType("int")], pointer=1), "value_type") is None
    assert member_of(CType("std::vector", [CType("int")]), "nothing") is None


def test_a_number_made_a_pointer_is_that_number_again(capsys) -> None:
    source = """
    void packs() { void *p = (void *)7; printf("%ld %ld\\n", (long)p, reinterpret_cast<long>(p)); }
    """
    assert printed(source, capsys) == ["7 7"]


def test_an_object_s_address_is_a_number_that_finds_it_again() -> None:
    held = object()
    assert pointer_at(address_of(held)) is held
    assert address_of(None) == 0 and address_of(pointer_at(3)) == 3


def test_a_variables_address_cast_to_a_wide_integer_is_the_address_a_cast_back_names(
    capsys,
) -> None:
    """``(unsigned long)&x`` of an ``int`` is its address, not ``u64`` of the number the cell
    holds: a program writes an address into C++ text for an interpreter to run - ROOT's gtest
    ``TTreeRegressions`` does, ``reinterpret_cast<std::size_t>(&ix)`` - and the pointer cast
    back must write into ``x`` itself."""
    source = """
    void packs() {
       int x = 7;
       unsigned long a = reinterpret_cast<std::size_t>(&x);
       printf("%d\\n", *(int *)a);
       *(int *)a = 9;
       printf("%d\\n", x);
    }
    """
    assert printed(source, capsys) == ["7", "9"]
