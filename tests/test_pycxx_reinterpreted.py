"""``reinterpret_cast`` between pointers to numbers, and two things code made by a tool writes.

A block of bytes cut up into arrays - a pool of ``char`` holding tensors of ``float`` - is how a
generated network keeps its memory. What each program prints here is what it prints compiled.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pycxx import run_program, translate
from pycxx.std.containers import reinterpreted, std


def run(tmp_path: Path, capsys: pytest.CaptureFixture[str], body: str) -> str:
    path = tmp_path / "cast.cxx"
    path.write_text("#include <cstdio>\n#include <vector>\n" + body)
    assert run_program([path], use_cache=False) == 0
    return capsys.readouterr().out


def test_tensors_share_the_bytes_of_the_pool_they_are_cut_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = """
struct Session {
   std::vector<char> pool;
   float *t = nullptr;
   double *d = nullptr;
   Session() : pool(64) {
      t = reinterpret_cast<float *>(pool.data() + 16);
      d = reinterpret_cast<double *>(pool.data());
   }
};
int main() {
   Session s;
   for (int i = 0; i < 4; i++) s.t[i] = i + 0.5;
   s.d[0] = 3.25;
   float *again = reinterpret_cast<float *>(s.pool.data() + 4 * 4);
   printf("%g %g %g %g\\n", again[3], s.d[0], s.d[2], s.t[0]);
}"""
    assert run(tmp_path, capsys, body) == "3.5 3.25 0.125 0.5\n"


def test_an_array_and_a_pointer_are_seen_as_other_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = """
int main() {
   unsigned int w[3] = {0, 1065353216u, 1073741824u};
   float *f = reinterpret_cast<float *>(w);
   unsigned int *p = w;
   float *g = reinterpret_cast<float *>(p + 1);
   printf("%g %g\\n", f[1], g[1]);
}"""
    assert run(tmp_path, capsys, body) == "1 2\n"


def test_a_cast_that_changes_no_numbers_is_the_pointer_itself() -> None:
    text = translate(
        "struct A { int x; };\n"
        "void f(float *p, A *a, void *v, int n) {\n"
        "   float *same = reinterpret_cast<float *>(p);\n"
        "   A *object = reinterpret_cast<A *>(v);\n"
        "   float **deep = reinterpret_cast<float **>(v);\n"
        "   float *made = reinterpret_cast<float *>(a);\n"
        "   float *of = reinterpret_cast<float *>(a->data());\n"
        "}\n"
    )
    assert "reinterpreted(" not in text


def test_bytes_past_the_last_whole_number_are_left_out() -> None:
    pool = std.vector["char"](11)
    numbers = reinterpreted(pool, "float", 1)
    numbers[:] = [1.0, 2.0]
    assert numbers.dtype == np.float32 and len(numbers) == 2
    assert reinterpreted(pool, "float", 5)[0] == 2.0


def test_what_is_no_block_of_numbers_is_handed_back() -> None:
    thing = object()
    assert reinterpreted(thing, "float") is thing
    block = np.zeros(2)
    assert reinterpreted(block, "a spelling that is no type") is block


def test_wide_characters_reinterpret_a_block_of_bytes() -> None:
    """``reinterpret_cast<wchar_t*>`` reads the bytes as the platform's wide characters -
    the emit layer has always asked for it, as it asks for any arithmetic type that is not
    a plain character, and the runtime answers at the platform's width."""
    seen = reinterpreted(np.zeros(2), "wchar_t")
    assert seen.dtype == np.int32 and len(seen) == 4


def test_a_braced_list_of_one_such_container_is_a_copy_of_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = """
typedef std::vector<float> V;
std::vector<float> same(V &v) { return {v}; }
std::vector<float> one(float v) { return {v}; }
std::vector<V> both(V &v, V &w) { return {v, w}; }
int main() {
   V a{1.f, 2.f};
   auto b = same(a);
   b[0] = 7;
   V c = {a};
   printf("%g %g %zu %zu %g %zu\\n", a[0], b[0], b.size(), c.size(), one(3)[0], both(a, b).size());
}"""
    assert run(tmp_path, capsys, body) == "1 7 2 2 3 2\n"


def test_a_using_declaration_in_a_function_brings_the_name_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = """
namespace lib { int twice(int x) { return 2 * x; } }
struct S { int go(int x) { using lib::twice; return twice(x); } };
int main() { using lib::twice; S s; printf("%d %d\\n", twice(4), s.go(5)); }"""
    assert run(tmp_path, capsys, body) == "8 10\n"
