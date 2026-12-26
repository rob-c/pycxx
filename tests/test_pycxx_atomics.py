"""``a = v`` of a ``std::atomic`` changes the value it keeps, and the name goes on being it.

Python's ``=`` gives a name to another object. An atomic is there for several threads to
read, so a thread that waits for ``go`` would wait for ever on the one ``go = true`` left.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate
from pycxx.std.stdlib import atomic_type

#: Every kind of name an atomic is assigned through: a global's, a member's, a reference's,
#: a pointer's, and one in the middle of an expression.
PROGRAM = r"""
#include <atomic>
std::atomic<int> waiting{3};
std::atomic<bool> go{false};
struct Both { std::atomic<int> n{1}; std::atomic_int m{2}; void set(int k) { n = k; m = n + 1; } };
void reset() { waiting = 0; go = true; }
void into(std::atomic<int> &a) { a = 9; }
int total() {
   reset();
   int found = waiting.load() * 10 + go.load();
   std::atomic<int> own{1};
   found = found * 10 + (own = 7) + 1 - own.load();
   into(own);
   found = found * 10 + own.load();
   std::atomic<int> *p = &own;
   *p = 5;
   found = found * 10 + own.load();
   Both both;
   both.set(3);
   both.m = both.m + 2;
   return (found * 10 + both.n.load()) * 10 + both.m.load();
}
"""


def test_an_atomic_assigned_to_keeps_the_value_and_stays_an_atomic() -> None:
    assert run_source(PROGRAM, "total.cxx") == 119536


STEPS = r"""
#include <atomic>
#include <cstdio>
static std::atomic<int> done;
struct Held { std::atomic<int> n{4}; };
int next() { return done++; }
void steps() {
   done = 0;
   int first = next(), second = next();
   int third = ++done, back = done--, under = --done;
   printf("%d %d %d %d %d %d\n", first, second, third, back, under, done.load());
   Held held;
   int kept = held.n++ * 10 + --held.n;
   std::atomic<long> big{7};
   long most = big++;
   done = 8;
   printf("%d %d %ld %ld %d\n", kept, held.n.load(), most, big.load(), done.load());
}
"""


def test_an_atomic_counted_where_its_value_is_used_stays_an_atomic(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_source(STEPS, "steps.C")
    assert capsys.readouterr().out == "0 1 3 3 1 1\n44 4 7 8 8\n"


def test_only_an_atomic_itself_is_stored_into() -> None:
    made = translate(
        "#include <atomic>\n"
        "void f() { std::atomic<int> a; std::atomic<int> *p = &a; int b;\n"
        "           p = nullptr; a = 2; b = 3; }",
        "f.C",
    )
    assert "a.assigned(2)" in made and "p = None" in made and "b = 3" in made


def test_the_atomic_a_host_makes_is_assigned_as_its_own_type() -> None:
    kept = atomic_type("bool")(False)
    assert kept.assigned(3) is True and kept.load() is True


EXCHANGED = r"""
#include <atomic>
#include <cstdio>
void exchanged() {
    std::atomic<int> a(5);
    int expected = 5;
    bool ok1 = a.compare_exchange_strong(expected, 6);
    int expected2 = 5;
    bool ok2 = a.compare_exchange_strong(expected2, 7);
    printf("%d %d %d %d\n", (int)ok1, (int)ok2, expected2, a.load());
}
"""


def test_a_failed_compare_exchange_writes_the_value_the_atomic_holds_into_expected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """C++ takes ``expected`` by reference, and a failed exchange writes the value the
    atomic was seen to hold into it - which is how a waiting loop learns what to try next.
    """
    run_source(EXCHANGED, "exchanged.cxx")
    assert capsys.readouterr().out == "1 0 6 6\n"


WEAKLY_EXCHANGED = r"""
#include <atomic>
#include <cstdio>
void weakly_exchanged() {
    std::atomic<int> a(2);
    int wanted = 4;
    bool gave = a.compare_exchange_weak(wanted, 9);
    printf("%d %d %d\n", (int)gave, wanted, a.load());
    wanted = 2;
    gave = a.compare_exchange_weak(wanted, 9);
    printf("%d %d %d\n", (int)gave, wanted, a.load());
}
"""


def test_a_weak_compare_exchange_also_writes_the_observed_value_back(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A weak exchange answers and reports like the strong one; only a waiting loop that
    retries cares that the strong one never fails for no reason.
    """
    run_source(WEAKLY_EXCHANGED, "weakly_exchanged.cxx")
    assert capsys.readouterr().out == "0 2 2\n1 2 9\n"


ALIASED = r"""
#include <atomic>
#include <cstdio>
void aliased() {
    std::atomic_bool firstWorker{true};
    bool expected = true;
    printf("%d %d\n", (int)firstWorker.compare_exchange_strong(expected, false), (int)expected);
    printf("%d %d\n", (int)firstWorker.compare_exchange_strong(expected, true), (int)expected);
    printf("%d\n", (int)firstWorker.load());
}
"""


def test_the_aliased_atomic_exchanges_as_the_template_one_does(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``std::atomic_bool`` is ``std::atomic<bool>``, so it answers the exchange too - which
    is how ROOT's snapshot test lets one worker of a slot loop in: ``firstWorker`` is
    declared as the alias, and the exchange is what decides the entry it returns."""
    run_source(ALIASED, "aliased.cxx")
    assert capsys.readouterr().out == "1 1\n0 0\n0\n"


ORDERS = r"""
#include <atomic>
#include <cstdio>
int orders() {
   std::atomic<int> a{1};
   a.store(4, std::memory_order_release);
   int old = a.fetch_add(1, std::memory_order_acq_rel);
   int now = a.load(std::memory_order_acquire);
   a.store(a.load(std::memory_order_relaxed), std::memory_order_seq_cst);
   printf("%d %d %d %d %d %d\n", old, now, a.load(), (int)std::memory_order_relaxed,
          (int)std::memory_order_consume, (int)std::memory_order_seq_cst);
   return 0;
}
"""


def test_atomic_memory_orders_are_named_and_accepted_by_the_runtime(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """C++ passes a memory order to ``load``, ``store`` and ``fetch_add`` by name.

    Python's atomic operations run under a lock, which gives the strongest ordering, so
    each name is accepted and the value changed whole."""
    assert run_source(ORDERS, "orders.cxx") == 0
    assert capsys.readouterr().out == "4 5 5 0 1 5\n"


def test_the_std_atomic_a_host_makes_accepts_memory_orders() -> None:
    from pycxx.std.containers import std

    orders = (std.memory_order_relaxed, std.memory_order_consume,
              std.memory_order_acquire, std.memory_order_release,
              std.memory_order_acq_rel, std.memory_order_seq_cst)  # fmt: skip
    assert tuple(order.value for order in orders) == (0, 1, 2, 3, 4, 5)
    a = atomic_type("int")(3)
    assert a.store(4, std.memory_order_release) is None
    assert a.fetch_add(2, std.memory_order_acq_rel) == 4
    assert a.load(std.memory_order_acquire) == 6
