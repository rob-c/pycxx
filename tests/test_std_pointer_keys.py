"""``std::map<T *, V>`` and ``std::set<T *>`` of objects that have no ``<`` of their own."""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import run_program

PROGRAM = r"""
#include <cstdio>
#include <map>
#include <set>
struct Slider { int at; };
int main() {
   Slider *low = new Slider{1}, *high = new Slider{2};
   std::map<Slider *, const char *> names;
   names[low] = "low";
   names[high] = "high";
   names[low] = "lowest";
   for (std::map<Slider *, const char *>::iterator it = names.begin(); it != names.end(); ++it)
      printf("%d %s\n", it->first->at, it->second);
   std::set<Slider *> seen;
   seen.insert(low); seen.insert(high); seen.insert(low);
   int sum = 0;
   for (auto *one : seen) sum = 10 * sum + one->at;
   printf("%d %d %d\n", (int)seen.size(), sum, (int)names.count(high));
   std::map<int, char> numbers;
   numbers[3] = 'c'; numbers[1] = 'a';
   for (auto &one : numbers) printf("%d%c", one.first, one.second);
   printf("\n");
   return 0;
}
"""


def test_objects_that_have_no_order_are_kept_in_the_order_they_came(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "pointers.cpp"
    source.write_text(PROGRAM)
    run_program([source], use_cache=False)
    assert capfd.readouterr().out == "1 lowest\n2 high\n2 12 1\n1a3c\n"
