"""Parameter packs expanded pattern by pattern, and template values inside types."""

from __future__ import annotations

import pytest

from pycxx import run_source
from pycxx.errors import Refusal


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
