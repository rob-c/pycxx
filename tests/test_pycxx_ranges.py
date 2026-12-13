"""Ranges of numbers copied, combined and filled, by iterators and by a library's pointers.

What the programs print is what they print when a C++ compiler builds them.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator

import numpy as np
import pytest

from pycxx import Dialect, Refusal, run_source, translate
from pycxx import runtime as plain
from pycxx.runtime.namespace import HostNamespace
from pycxx.std import containers, istreams, objects, strings
from pycxx.std.arith import f32
from pycxx.std.containers import std

VECTORS = """
#include <algorithm>
#include <functional>
#include <iostream>
#include <vector>
std::vector<float> a{1, 2, 3};
std::vector<float> b{10, 20, 30, 40};
void show(const std::vector<float> &v) { for (float x : v) std::cout << x << " "; }
"""


def printed(capsys, body: str, more: str = VECTORS) -> str:
    run_source(f"{more}\nvoid run() {{ {body} }}\n", "run.C")
    return capsys.readouterr().out.strip()


def test_two_ranges_are_combined_into_a_third_that_may_be_one_of_them(capsys):
    body = """
    float *it = b.data() + 1;
    std::transform(a.begin(), a.end(), it, a.begin(), std::plus<float>()); show(a);
    std::transform(a.begin(), a.end(), b.begin(), b.begin(),
                   [](float x, float y) { return x - y; }); show(b);
    """
    assert printed(capsys, body) == "21 32 43 11 12 13 40"


def test_an_operation_on_whole_ranges_gives_what_it_gives_one_by_one(capsys):
    body = """
    std::vector<float> out(4);
    std::transform(a.begin(), a.end(), b.begin(), out.begin() + 1, std::multiplies<float>());
    show(out);
    std::transform(a.begin(), a.end(), b.begin(), out.begin(), std::minus<>()); show(out);
    std::transform(b.begin(), b.begin() + 3, b.begin() + 1, b.begin() + 1, std::plus<float>());
    show(b);
    """
    # the last writes what it reads next, so each is the sum of all before it
    assert printed(capsys, body) == "0 10 40 90 -9 -18 -27 90 10 30 60 100"


def test_transform_is_given_one_range_or_two():
    with pytest.raises(Refusal, match="std::transform with 3 arguments"):
        translate("void f(std::vector<int> v) { std::transform(v.begin(), v.end(), v.begin()); }")


def test_a_range_is_copied_from_a_place_in_a_vectors_memory(capsys):
    body = """
    std::vector<float> out(5);
    std::copy(b.data() + 1, b.data() + 3, out.begin() + 2); show(out);
    std::copy(b.begin(), b.begin() + 3, b.begin() + 1); show(b);
    """
    assert printed(capsys, body) == "0 0 20 30 0 10 10 20 30"


def test_a_place_in_characters_is_text_and_in_a_vector_of_vectors_is_the_vectors():
    python = translate(
        "void f(std::vector<char> c, std::vector<std::vector<int>> v, std::vector<int> i) {\n"
        "  auto x = c.data(); auto y = v.data(); auto z = i.data() + 2; }"
    )
    assert "z = pointer_moved(i.data(), 2)" in python and "x = c.data()" in python


def test_numbers_of_another_kind_are_copied_one_by_one(capsys):
    body = """
    std::vector<double> wide(3);
    std::copy(a.begin(), a.end(), wide.begin());
    std::vector<int> whole(3);
    std::copy(b.begin(), b.begin() + 3, whole.begin());
    std::cout << wide[2] << " " << whole[1];
    """
    assert printed(capsys, body) == "3 20"


def test_a_range_is_filled_with_a_value(capsys):
    body = """
    std::fill(a.begin() + 1, a.end(), 2.5); show(a);
    float raw[3] = {1, 1, 1};
    std::fill(raw, raw + 2, 7);
    std::vector<int> whole(2);
    std::fill(whole.begin(), whole.end(), 4.9);
    std::cout << raw[1] << raw[2] << whole[0] << whole[1];
    """
    assert printed(capsys, body) == "1 2.5 2.5 7144"
    with pytest.raises(Refusal, match="std::fill with 2 arguments"):
        translate("void f(std::vector<int> v) { std::fill(v.begin(), v.end()); }")


# the same from Python


def test_the_algorithms_are_there_by_their_names_from_python():
    held = std.vector["float"]([1, 2, 3])
    std.fill(held.begin(), held.end(), 4)
    assert list(held) == [4, 4, 4]
    assert std.plus["float"]()(0.1, 0.2) == float(np.float32(0.1 + 0.2))
    assert std.minus["int"]()(7, 9) == -2 and std.multiplies[""]()(3, 4) == 12
    assert std.plus["string"]()("a", "b") == "ab"


def test_only_floating_point_memory_is_filled_at_once():
    text, whole = ["a", "b"], np.zeros(2, dtype=np.int32)
    objects.fill_range(text, 0, None, "c")
    objects.fill_range(whole, 1, None, 3)
    assert text == ["c", "c"] and whole.tolist() == [0, 3]


def test_memory_that_does_not_fit_is_not_combined_at_once():
    two, three = np.ones(2, np.float32), np.ones(3, np.float32)
    add = std.plus["float"]()
    made = [0.0, 0.0]
    strings.transformed(two, 0, 2, made, 0, add, three, 0)  # a list is no memory
    assert made == [2, 2]
    wide = np.zeros(2)
    strings.transformed(two, 0, 2, wide, 0, add, three, 0)  # of doubles
    assert wide.tolist() == [2, 2]
    with pytest.raises(IndexError):
        strings.transformed(three, 0, 3, np.zeros(3, np.float32), 0, add, two, 0)
    with pytest.raises(IndexError):
        strings.transformed(three, 0, 3, two, 0, None)


def test_a_float_is_rounded_whatever_it_is_given_as():
    assert f32(0.1) == f32(np.float64(0.1)) == float(np.float32(0.1)) and f32(2) == 2.0
    assert f32(np.array([0.1, 2])).tolist() == [float(np.float32(0.1)), 2.0]


# a stream's place


def test_a_stream_is_read_again_from_a_place_in_it():
    stream = istreams.istringstream("ab 12 é 7")
    assert stream.extract("std::string") == "ab" and stream.tellg() == 2
    assert stream.seekg(3).extract("int") == 12
    assert stream.seekg(-1, "end").extract("int") == 7
    assert stream.seekg(0).seekg(3, "cur").extract("int") == 12
    assert stream.extract("std::string") == "é" and stream.tellg() == 8


def test_a_failed_stream_has_no_place_until_it_is_cleared():
    stream = istreams.istringstream("ab 12")
    assert stream.seekg(9).fail() and stream.tellg() == -1
    assert stream.seekg(0).fail()
    stream.clear()
    assert stream.seekg(3).extract("int") == 12


# a library's own types


class Plan:
    """A structure of the library's, made of two numbers."""

    def __init__(self, begin: int = 0, end: int = 0) -> None:
        self.begin, self.end = begin, end


class Tensor:
    def __init__(self) -> None:
        self.array = np.arange(6, dtype=np.float32)

    def Data(self) -> np.ndarray:
        return self.array


Graph = type("Graph", (), {"__init__": lambda self: setattr(self, "nodes", Tensor())})
LIBRARY = types.SimpleNamespace(
    Memory=types.SimpleNamespace(
        Plan=Plan, longest=lambda plans: max(one.end - one.begin for one in plans)
    ),
    Graph=Graph, Tensor={"float": Tensor}, std=std,
)  # fmt: skip
HOST = HostNamespace(lambda: LIBRARY)
LAB = Dialect(
    name="lab-ranges",
    host="LAB",
    host_namespace="Lab",
    runtime="lab_ranges_runtime",
    runtime_names=frozenset(plain.__all__) | {"LAB"},
    host_object=HOST,
    templates=frozenset({"Tensor"}),
    method_returns={("Tensor", "Data"): "T*", ("Graph", "Name"): "const char*"},
    data_members={("Graph", "nodes"): "Tensor<float>"},
    associated={"longest": "Lab::Memory::longest"},
)


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch) -> Iterator[Dialect]:
    module = types.ModuleType("lab_ranges_runtime")
    module.__dict__.update({name: getattr(plain, name) for name in plain.__all__}, LAB=HOST)
    monkeypatch.setitem(sys.modules, "lab_ranges_runtime", module)
    monkeypatch.setattr(
        containers, "TYPE_RESOLVER", lambda name: {"Lab::Memory::Plan": Plan}.get(name)
    )
    yield LAB


def test_a_range_begins_at_a_place_a_librarys_tensor_points_to(lab):
    source = """
    double f(Graph &g, Tensor<float> &t, Tensor<> &u) {
       std::vector<float> out(2);
       std::copy(g.nodes.Data() + 2, g.nodes.Data() + 4, out.begin());
       const float *p = t.Data() + 1;
       return out[0] * 100 + out[1] * 10 + p[0];
    }
    double run() { Graph g; return f(g, g.nodes, g.nodes); }
    """
    assert run_source(source, "run.C", dialect=lab) == 231
    python = translate("void f(Graph g) { auto a = g.other; auto b = g.Name(); }", "g.C", lab)
    assert "a = g.other" in python


def test_a_librarys_function_is_found_in_the_namespace_of_what_it_is_given(lab):
    source = """
    int run() {
       std::vector<Lab::Memory::Plan> plans;
       plans.push_back({2, 7});
       plans.push_back({1, 3});
       return longest(plans);
    }
    """
    assert run_source(source, "run.C", dialect=lab) == 5


def test_a_braced_list_no_class_takes_is_held_as_it_is(lab):
    plans = std.vector["Lab::Memory::Plan"]()
    plans.push_back([1, 2, 3])  # a Plan takes two
    others = std.vector["Lab::Other"]()
    others.push_back([1])
    pointers = std.vector["Lab::Memory::Plan*"]()
    pointers.push_back([1, 2])
    assert [plans[0], others[0], pointers[0]] == [[1, 2, 3], [1], [1, 2]]


def test_a_librarys_container_takes_a_braced_list_whole(monkeypatch: pytest.MonkeyPatch):
    """``{2, 4}`` is a two and a four, as C++'s list constructor has it, not two fours."""
    numbers = {"Lab::Ints": std.vector["int"]}
    monkeypatch.setattr(containers, "TYPE_RESOLVER", numbers.get)
    rows = std.vector["Lab::Ints"]()
    rows.push_back([2, 4])
    rows.push_back([])
    assert [list(row) for row in rows] == [[2, 4], []]


# loops that move numbers

LOOP = "void run(float *out, const float *in, double *wide, int *whole, int n, int k) {{ {} }}"


def translated(body: str) -> str:
    return translate(LOOP.format(body))


def test_loops_over_pointers_move_numbers_as_they_do_one_by_one(capsys):
    program = """
    #include <iostream>
    void positive(float *out, const float *in, int n, int k) {
       for (int i = 0; i < n; i++) out[i] = ((in[k + i] > 0) ? in[k + i] : 0);
    }
    void show(float *p) { for (int i = 0; i < 6; ++i) std::cout << p[i] << " "; }
    void run() {
       float a[6] = {-1, 2, -3, 4, 0.1, -0.5}, b[6];
       float *p = a, *q = b;
       positive(b, a, 6, 0); show(b);
       positive(a + 1, a, 5, 0); show(a);
       for (int i = 1; i < 4; ++i) { p[i + 2] = q[i]; } show(a);
       for (int i = 0; i < 6; ++i) p[i] = q[i] <= 0.1 ? q[i] : 7.5;
       show(a);
    }
    """
    run_source(program, "run.C")
    shown = capsys.readouterr().out.split()
    assert shown[:12] == "0 2 0 4 0.1 0 -1 0 0 0 0 0".split()
    assert shown[12:] == "-1 0 0 2 0 4 0 7.5 0 7.5 7.5 0".split()  # 0.1f is more than 0.1


def test_what_a_loop_moves_is_said_by_its_two_places():
    python = translated("for (int i = 2; i < n; ++i) out[i + k * 2] = in[k + i];")
    assert "if not moved_at_once(range(2, n), out, k * 2, in_, k):" in python
    assert "for i in range(2, n):" in python


@pytest.mark.parametrize(
    "body",
    [
        "for (int i = 0; i < n; i += 2) out[i] = in[i];",
        "for (int i = 0; i < n; ++i) out[i] += in[i];",
        "for (int i = 0; i < n; ++i) { out[i] = in[i]; k = 1; }",
        "for (int i = 0; i < n; ++i) wide[i] = in[i];",
        "for (int i = 0; i < n; ++i) whole[i] = whole[i + k];",
        "for (int i = 0; i < n; ++i) out[i] = in[k];",
        "for (int i = 0; i < n; ++i) out[i] = in[i + i];",
        "for (int i = 0; i < n; ++i) out[i] = in[i + whole[i]];",
        "for (int i = 0; i < n; ++i) (out + 1)[i] = in[i];",
        "for (int i = 0; i < n; ++i) out[i] = in[i] == 0 ? in[i] : 1;",
        "for (int i = 0; i < n; ++i) out[i] = in[i] > 0 ? in[i] : k;",
        "for (int i = 0; i < n; ++i) out[i] = in[i] > 0 ? 1 : 0;",
        "for (int i = 0; i < n; ++i) out[i] = in[i] > 0 ? in[i + k] : 0;",
        "for (int i = 0; i < n; ++i) out[i] = k > 0 ? in[i] : 0;",
        "for (int i = 0; i < n; ++i) out[i] = k ? in[i] : 0;",
        "for (int i = 0; i < n; ++i) out[i] = unknown[i];",
        "for (int i = 0; i < n; ++i) { float x = in[i]; }",
    ],
)
def test_any_other_loop_is_a_turn_of_pythons_for_each_of_its_own(body):
    assert "moved_at_once" not in translated(body)


def test_numbers_are_moved_at_once_only_where_there_is_room_for_them():
    two, three, wide = np.ones(2, np.float32), np.ones(3, np.float32), np.zeros(3)
    assert not objects.moved_at_once(range(3), two, 0, three, 0)
    assert not objects.moved_at_once(range(2), three, 0, two, -1)
    assert not objects.moved_at_once(range(2), wide, 0, two, 0)
    assert not objects.moved_at_once(range(2), [0, 0], 0, two, 0)
    assert objects.moved_at_once(range(2), three, 1, np.zeros(2, np.float32), 0)
    assert three.tolist() == [1, 0, 0]


def test_one_range_is_changed_into_another_and_a_text_in_its_place(capsys):
    body = """
    std::vector<float> out(3);
    std::transform(a.begin(), a.end(), out.begin(), [](float x) { return x * x; }); show(out);
    std::string word = "abc";
    std::transform(word.begin(), word.end(), word.begin(), ::toupper); std::cout << word;
    """
    assert printed(capsys, body) == "1 4 9 ABC"


def test_what_holds_no_numbers_is_copied_one_by_one():
    words = ["", "", ""]
    assert strings.transformed(["a", "b"], 0, None, words, 1, None) == ["", "a", "b"]
    assert "x = LAB.made().data()" in translate("void f() { auto x = made().data(); }", "f.C", LAB)
