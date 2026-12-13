"""Members and enumerators called what Python keeps for itself - ``in``, ``is``, ``None`` -
and those of an ``enum class`` inside a class.

Each program is one Clang compiles, and what it is to print is what Clang's prints.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import run_program

MEMBERS = r"""
#include <cstdio>
struct In { int a = 1; int lambda() const { return a; } };
struct K {
   enum { none, is_not, and_, from_here, with, as };
   In in;
   int is = 2;
   K *from = nullptr;
   static int def;
   static const int half = with + 1;
   static int yield() { return def; }
   int pass() { return this->is + in.a + with; }
   int twice() { return 2 * pass() + yield(); }
};
int K::def = 5;
int main()
{
   K k, *p = &k;
   k.in.a = 3;
   p->is = 4;
   p->from = p;
   int y = (k.is = 6);
   p->is += 2;
   printf("%d %d %d %d\n", k.pass(), p->twice(), y, p->from->is);
   printf("%d %d %d\n", k.in.lambda(), K::def + k.def, K::yield() + K::as + K::half);
   return 0;
}
"""

ENUMERATORS = r"""
#include <cstdio>
enum class Way { in, out = 4, None };
enum Side { left, pass, id };
struct Gate { enum class State { open, None, as }; State now = State::None; enum { is, not_ }; };
int main()
{
   enum class Local { from, None };
   enum { lambda = 9 };
   Way w = Way::in;
   Side s = Side::pass;
   Gate g;
   printf("%d %d %d %d %d\n", (int)w, (int)Way::None, w == Way::in, (int)s, (int)Side::id);
   printf("%d %d %d %d\n", (int)g.now, (int)Gate::State::as, (int)Local::None, lambda);
   g.now = Gate::State::open;
   switch (g.now) {
      case Gate::State::None: puts("none"); break;
      case Gate::State::open: puts("open"); break;
      default: break;
   }
   return 0;
}
"""


NESTED = r"""
#include <cstdio>
struct Gate {
   enum class State { open, shut, jammed = 7 };
   static const int worst = (int)State::jammed;
   static const int worse = Gate::worst + 1;
   State now = State::shut;
   State other() const { return now == State::open ? State::shut : State::open; }
};
int main()
{
   Gate g;
   printf("%d %d %d\n", (int)g.now, (int)Gate::State::jammed, Gate::worst);
   g.now = g.other();
   printf("%d %d\n", (int)g.now, Gate::worse);
   return 0;
}
"""


@pytest.mark.parametrize(("source", "printed"), [
    (MEMBERS, "15 35 6 8\n3 10 15\n"),
    (ENUMERATORS, "0 5 1 1 2\n1 2 1 9\nopen\n"),
    (NESTED, "1 7 7\n0 8\n"),
])  # fmt: skip
def test_a_member_or_an_enumerator_is_found_by_its_name_wherever_it_is_used(
    source: str, printed: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "words.cpp").write_text(source)
    assert run_program([tmp_path / "words.cpp"], use_cache=False) == 0
    assert capfd.readouterr().out == printed
