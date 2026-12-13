"""Counting loops with nothing in them, which C++ programs pass the time with."""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import run_program, translate


@pytest.mark.parametrize("body", [";", "{}", "{ ; {} }"])
def test_a_loop_that_only_counts_is_its_bounds_alone(body: str) -> None:
    made = translate(f"void f(int n) {{ for (volatile int i = 0; i < n; ++i) {body} }}")
    assert "for i in" not in made
    assert "    range(0, n)\n" in made


def test_a_loop_with_a_statement_in_it_is_still_a_loop() -> None:
    made = translate("void f(int n) { int k = 0; for (int i = 0; i < n; ++i) { ; ++k; } }")
    assert "for i in range(0, n):" in made


@pytest.mark.parametrize("loop, kept", [
    ("for (i = 0; i < n; i++) k += i;", True),
    ("for (i = 10; i > n; i -= 3) k += i;", True),
    ("for (i = 0; i < n; i++) { if (k > 3) break; k += i; }", False),  # leaves i where it is
    ("for (i = 0; i < n + i; i++) k += i;", False),  # a bound that moves
    ("for (i = 0; i < n; i++) { i += k; }", False),
    ("for (i += 1; i < n; i++) k += i;", False),
    ("for (k = 0, i = 0; i < n; i++) k += i;", False),
    ("for (at[0] = 0; at[0] < n; at[0]++) k += 1;", False),
    ("for (g = 0; g < n; g++) k += 1;", False),  # which a function called could read
    ("for (i = 0; ; i++) return;", False),
])  # fmt: skip
def test_a_counter_declared_before_its_loop_is_counted_by_range_too(loop: str, kept: bool) -> None:
    made = translate(f"int g; void f(int n) {{ int i, k = 0; int at[2]; {loop} }}")
    assert (" = range(" in made) is kept


#: A counter after its loops, as a compiled C++ prints them: ``5 10 4 | 7 7 | -2 12 | 0``.
AFTER = r"""
#include <cstdio>
int main() {
   int i, n = 5, sum = 0;
   for (i = 0; i < n; i++) sum += i;
   printf("%d %d", i, sum);
   for (i = 0; i < n; i++) { if (i == 4) break; }
   printf(" %d |", i);
   for (i = 7; i < n; i++) sum = 0;
   printf(" %d", i);
   for (i = 1; i < n; i += 3) { if (i == 1) continue; sum = i; }
   printf(" %d |", i);
   for (i = 10; i >= 0; i -= 4) sum = i + 10;
   printf(" %d %d |", i, sum);
   int j = 3;
   for (j = j - 3; j < 0; j++) sum = 0;
   printf(" %d\n", j);
   return 0;
}
"""


def test_a_counter_declared_before_its_loop_is_one_step_past_its_end(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "after.cpp"
    source.write_text(AFTER)
    run_program([source], use_cache=False)
    assert capfd.readouterr().out == "5 10 4 | 7 7 | -2 12 | 0\n"


#: What ROOT prints for it is ``6 10``.
PROGRAM = r"""
#include <cstdio>
int asked = 0;
int start() { return ++asked; }
int main() {
   for (int i = start(); i < 1000000000; ++i) ;
   int j;
   for (j = 0; j < 10; ++j) ;
   for (int k = 0; k < start() && k < 4; ++k) {}
   printf("%d %d\n", asked, j);
   return 0;
}
"""


def test_bounds_are_asked_once_and_a_counter_from_outside_keeps_its_end(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "counting.cpp"
    source.write_text(PROGRAM)
    run_program([source], use_cache=False)
    assert capfd.readouterr().out == "6 10\n"
