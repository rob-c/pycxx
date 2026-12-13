"""A number passed to one of the program's own functions is what its parameter holds.

Every expected line is what a C++ compiler's program prints.
"""

from __future__ import annotations

import pytest

from pycxx import translate
from pycxx.execute import run_program

SOURCE = r"""
#include <cstdio>
#include <memory>
struct Base { float held; Base() : held(0) {} void Set(float v) { held = 1000 * v; } };
struct Track : public Base {
   int n;
   Track(const Track &other) : n(other.n) {}
   Track(int count) : n(count * 2) {}
   void Both(float v) { Set(v * 3.0); }
   static double Twice(float x) { return 2.0 * x; }
};
double twice(float x) { return 2.0 * x; }
int whole(int n) { return n * 2; }
int small(unsigned char c) { return c + 1; }
long wide(unsigned int c) { return c; }
int truth(bool b) { return b + 1; }
double same(double x) { return x * 2; }
double either(float x) { return x; }
double either(double x, int n) { return x * n; }
int chosen(int n) { return 1; }
int chosen(double x) { return 2; }
template <typename T> double any(T x) { return x; }
int main() {
   double d = 0.1; int big = 300, less = -1; unsigned short few = 7; bool yes = true;
   Track t(2.7);
   t.Both(d);
   printf("%d %.9g\n", t.n, t.held);
   Track *p = &t; p->Set(d); printf("%.9g\n", p->held);
   auto shared = std::make_shared<Track>(3); shared->Set(d); printf("%.9g\n", shared->held);
   printf("%.17g %.17g\n", twice(d), Track::Twice(d));
   printf("%d %d %d ", whole(2.7), small(big), small(few));
   printf("%ld %ld %ld\n", wide(less), wide(5), wide(-5));
   printf("%d %d %d %d\n", truth(big), truth(0.5), truth(yes), whole(yes));
   printf("%.17g %.17g %.17g\n", same(d), either(d), either(d, 2.9));
   printf("%d %d %.17g\n", chosen(1), chosen(1.5), any(d));
}
"""

PRINTED = """4 300
100
100
0.20000000298023224 0.20000000298023224
4 45 8 4294967295 5 4294967291
2 2 2 2
0.20000000000000001 0.10000000149011612 0.20000000000000001
1 2 0.10000000000000001
"""


def test_a_number_is_converted_to_the_type_of_the_parameter_it_is_passed_to(tmp_path, capfd):
    path = tmp_path / "passing.cxx"
    path.write_text(SOURCE)
    run_program([path], [], use_cache=False)
    assert capfd.readouterr().out == PRINTED


@pytest.mark.parametrize(
    ("call", "written"),
    [
        ("twice(d)", "twice(d)"),  # a double for a double: nothing to do
        ("whole(n)", "whole(n)"),
        ("whole(3)", "whole(3)"),
        ("single(f)", "single(f)"),
        ("single(d)", "single(f32(d))"),
        ("single(f * f)", "single(f32(f * f))"),  # rounded as the product is, and once
        ("plain(7)", "plain(7)"),
        ("plain(n)", "plain(u32(n))"),
        ("whole(elsewhere(n))", "whole(CXX.elsewhere(n))"),  # what it gives is not known
        ("single(elsewhere(n))", "single(f32(CXX.elsewhere(n)))"),
        ("text(n)", "text(n)"),  # an object is made of it, which is not done here
    ],
)
def test_nothing_is_written_for_an_argument_that_is_its_parameters_type(call, written):
    source = (
        "double twice(double x) { return x; } int whole(int n) { return n; }\n"
        "float single(float x) { return x; } int plain(unsigned n) { return n; }\n"
        "struct Made { Made(int n) {} }; int text(Made m) { return 1; }\n"
        f"void run(double d, int n, float f) {{ {call}; }}\n"
    )
    assert f"    {written}\n" in translate(source)
