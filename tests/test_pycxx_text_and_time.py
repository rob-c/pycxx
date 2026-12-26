"""Parts of strings compared and copied, and durations recounted and added to a clock's times."""

from __future__ import annotations

import pytest

from pycxx.execute import run_source
from pycxx.std.chrono import Duration, TimePoint


@pytest.mark.parametrize(
    ("expression", "printed"),
    [
        ('s.compare("none:abc")', "0"),
        ('s.compare(0, 5, "none:")', "0"),
        ('s.compare(0, 4, "nonf") < 0', "1"),
        ('s.compare(5, 3, "xabc", 1, 3)', "0"),
        ('s.compare(0, 4, "nonesuch", 4)', "0"),
        ("std::string(p, 3)", "hel"),
        ("std::string((const char *)v, 3)", "hel"),
        ("std::string(s, 5, 2)", "ab"),
        ('std::string("a\\0b", 3).length()', "3"),
        ("std::string(heap, 4).length()", "4"),
        ("std::string(3, 'x')", "xxx"),
    ],
)
def test_a_part_of_a_string_is_what_cxx_takes(expression: str, printed: str, capsys) -> None:
    run_source(
        '#include <string>\n#include <iostream>\nvoid f() { std::string s = "none:abc"; '
        'const char *p = "hello"; const void *v = p; char *heap = new char[4]; heap[0] = 104; '
        "heap[1] = 0; heap[2] = 105; heap[3] = 0;"
        f"std::cout << ({expression}) << std::endl; }}",
        "f.C",
    )
    assert capsys.readouterr().out == printed + "\n"


def test_a_duration_is_cast_where_it_is_asked_for(capsys) -> None:
    run_source(
        """
#include <chrono>
#include <iostream>
void f() {
   using namespace std::chrono;
   auto from = std::chrono::steady_clock::now();
   auto to = from + std::chrono::milliseconds(750) * 2;
   std::cout << std::chrono::duration_cast<std::chrono::milliseconds>(to - from).count() << " "
             << std::chrono::duration_cast<std::chrono::seconds>(to - from).count() << std::endl;
   std::cout << (from < to) << (to <= from) << std::endl;
}
""",
        "f.C",
    )
    assert capsys.readouterr().out == "1500 1\n10\n"


def test_durations_and_times_have_the_arithmetic_of_chrono() -> None:
    tick = Duration(3, 1e-3, real=False)
    assert (2 * tick).count() == 6 and (tick / 2).count() == 1
    assert tick / Duration(1, 1e-3, real=False) == 3
    assert tick / Duration(2, 1e-3) == pytest.approx(1.5)
    assert tick <= Duration(3, 1e-3) and not tick < Duration(3, 1e-3)
    now = TimePoint(8.0)
    assert now - Duration(3) == TimePoint(5.0) and now != 8.0
    assert now <= TimePoint(8.0) and (now - TimePoint(7.0)).count() == 10**9


def test_clock_counts_processor_time_in_clocks_per_sec(capsys) -> None:
    run_source(
        """
#include <ctime>
#include <iostream>
void f() {
   clock_t before = clock();
   clock_t after = clock();
   std::cout << CLOCKS_PER_SEC << " " << (after >= before) << (before >= 0) << std::endl;
}
""",
        "f.C",
    )
    assert capsys.readouterr().out == "1000000 11\n"


def test_a_time_point_type_is_named_with_its_clock_and_makes_the_point(capsys) -> None:
    run_source(
        """
#include <chrono>
#include <iostream>
void f() {
   std::chrono::time_point<std::chrono::steady_clock> start = std::chrono::steady_clock::now();
   std::chrono::time_point<std::chrono::steady_clock> zero;
   std::cout << (zero <= start) << (zero < start) << std::endl;
}
""",
        "f.C",
    )
    assert capsys.readouterr().out == "11\n"


def test_the_time_point_kind_wraps_a_point_already_made_whatever_clock_it_is_given() -> None:
    from pycxx.std.chrono import chrono

    kind = chrono.time_point["std::chrono::steady_clock"]
    point = kind(3.5)
    assert kind(point) is point and point.seconds == 3.5
