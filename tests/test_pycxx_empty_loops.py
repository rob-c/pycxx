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
