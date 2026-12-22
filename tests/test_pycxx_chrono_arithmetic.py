"""``std::chrono`` arithmetic as translated programs do it: common ticks, literals, points."""

from __future__ import annotations

from pycxx import run_source


def test_a_sum_of_durations_counts_in_the_finer_tick(capsys) -> None:
    """``milliseconds(5) + microseconds(500)`` is 5500 microseconds and
    ``seconds(2) - milliseconds(300)`` is 1700 milliseconds - the common type's
    tick, which the coarser count used to truncate to 5 and 1."""
    source = r"""
    #include <chrono>
    #include <cstdio>
    void p() {
       auto a = std::chrono::milliseconds(5) + std::chrono::microseconds(500);
       auto b = std::chrono::seconds(2) - std::chrono::milliseconds(300);
       printf("%lld %lld\n", (long long)a.count(), (long long)b.count());
       std::chrono::milliseconds zero(0);
       printf("%d\n", (int)zero.zero().count());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5500 1700\n0\n"


def test_the_chrono_literals_are_durations_with_count(capsys) -> None:
    """``5ms`` with ``using namespace std::chrono_literals`` is ``milliseconds(5)``,
    counted exactly - where the timedelta it used to be had no ``count()`` at all."""
    source = r"""
    #include <chrono>
    #include <cstdio>
    using namespace std::chrono_literals;
    void p() {
       auto d = 5ms;
       auto s = 2s;
       printf("%lld %lld\n", (long long)d.count(), (long long)s.count());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5 2\n"


def test_a_time_point_adds_durations_and_compares(capsys) -> None:
    """``t + 5ms`` is a point, points compare with ``<=``, and a clock's own
    ``duration`` names the nanosecond tick the difference of two points counts in."""
    source = r"""
    #include <chrono>
    #include <cstdio>
    void p() {
       auto t0 = std::chrono::steady_clock::now();
       auto t1 = t0 + std::chrono::milliseconds(5);
       printf("%d\n", (int)(t0 <= t1));
       auto t0 = std::chrono::high_resolution_clock::now();
       auto t1 = t0;
       std::chrono::high_resolution_clock::duration d = t1 - t0;
       printf("%d\n", (int)(d.count() == 0));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n1\n"


def test_duration_cast_recounts_in_the_tick_asked_for(capsys) -> None:
    """``duration_cast<seconds>(milliseconds(1500))`` is one second - the template
    arguments must reach the call, where the parser read them as a comparison."""
    source = r"""
    #include <chrono>
    #include <cstdio>
    void p() {
       std::chrono::milliseconds m(1500);
       auto s = std::chrono::duration_cast<std::chrono::seconds>(m);
       printf("%lld\n", (long long)s.count());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n"


def test_a_task_can_scale_a_duration_literal_by_its_thread_number(capsys) -> None:
    source = r"""
    #include <chrono>
    #include <cstdio>
    using namespace std::chrono_literals;
    void p() {
       unsigned int id = 7;
       auto delay = id * 1us;
       auto fraction = 3ms * 1.5;
       printf("%lld %.1f\n", (long long)delay.count(), fraction.count());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "7 4.5\n"


def test_a_duration_scaled_by_a_number_counts_in_its_own_tick(capsys) -> None:
    """``2 * milliseconds(5)`` is ``milliseconds(10)`` and ``d / 2`` is half of it: C++
    scales a duration by its rep, which a thread's number of microseconds is - the
    ``sleep_for(threadId * 1us)`` ROOT's own slot tests wait with."""
    source = r"""
    #include <chrono>
    #include <cstdio>
    void p() {
       auto d = 2 * std::chrono::milliseconds(5);
       auto e = std::chrono::microseconds(4) * 3;
       printf("%lld %lld\n", (long long)d.count(), (long long)e.count());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "10 12\n"
