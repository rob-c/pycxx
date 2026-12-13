"""Members named by words Python keeps for itself - ``in``, ``from``, ``is`` - which C++ does not.

What is expected here is what clang 17 prints of the same program compiled.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate

PROGRAM = r"""
#include <cstdio>
struct Inner { double *d; int k; };
struct Based { int from; static int pass; int is() const { return from * 2; } };
int Based::pass = 4;
struct Outer : Based { Inner in; Outer() { from = 1; this->from += 1; in.k = 5; } };
void raise_by(int &held, int *also) { held += 1; *also += 10; }
void members() {
   Outer *o = new Outer;
   o->in.d = new double[3];
   o->in.k = 2;
   o->in.d[o->in.k] = 1.5;
   o->from = 7;
   o->from++;
   raise_by(o->from, &o->in.k);
   int both = (o->from = 20) + o->is();
   Outer copied = *o;
   printf("%d %g %d %d %d %d\n", o->in.k, o->in.d[2], o->from, both, copied.from, o->pass);
}
"""


def test_a_member_named_by_a_python_keyword_is_read_and_written(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_source(PROGRAM, "members.C")
    assert capsys.readouterr().out == "12 1.5 20 60 20 4\n"


def test_a_librarys_member_keeps_the_name_the_library_gives_it() -> None:
    source = "struct A { int k; }; void f(Held *h, A *a) { h->import(a->k); a->from; }"
    made = translate(source, "library.C")
    assert "getattr(h, 'import')(a.k)" in made
    assert "getattr(a, 'from')" in made
