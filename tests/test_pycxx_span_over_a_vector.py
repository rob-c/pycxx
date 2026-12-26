"""A span or a pointer into a ``std::vector``: it names the vector's own elements.

A ``std::vector`` is not an array here, so ``&v[0]`` is an ``ItemRef`` at the element.
Moving it, comparing it and making a ``std::span`` of two of them must all speak of the
vector's elements, and the span writes back into the vector. What the program prints here
is what clang prints of the same program compiled.
"""

from __future__ import annotations

import pytest

from pycxx import run_source
from pycxx.std import containers
from pycxx.std.buffers import pointer_diff, pointer_moved, pointer_order, same_pointer
from pycxx.std.cells import ItemRef

PROGRAM = r"""
#include <cstdio>
#include <numeric>
#include <span>
#include <vector>
void spans() {
   std::vector<double> v{1.0, 2.0, 3.0, 4.0};
   std::vector<std::span<const double>> batch;
   batch.emplace_back(&(v[0]), &(v[0]) + 2);
   batch.emplace_back(&(v[0]) + 2, &(v[0]) + 4);
   for (auto const &s : batch) {
      printf("%zu:", s.size());
      for (double x : s) printf(" %g", x);
      printf("\n");
   }
   const auto total = std::accumulate(batch.begin(), batch.end(), 0,
       [](std::size_t acc, const std::span<const double> &s) { return acc + s.size(); });
   printf("total %zu\n", total);
   auto it = batch.begin();
   printf("%g %g\n", (*it)[0], (*it)[1]);
   ++it;
   printf("%g %d\n", (*it)[0], it != batch.end());
   std::span<double> w(&(v[0]), &(v[0]) + 2);
   w[1] = 99.0;
   printf("%g %zu\n", v[1], w.size());
   double *p = &(v[0]) + 1;
   printf("%g %ld %d %d\n", *p, (long)(p - &(v[0])), p == &(v[0]) + 1, p < &(v[0]) + 3);
   std::vector<double> same{5.0, 5.0, 5.0};
   printf("%d %d\n", &(same[0]) == &(same[2]), &(same[1]) == &(same[1]));
}
"""


def test_a_span_built_from_a_vectors_pointers_reads_and_writes_that_vector(capsys) -> None:
    run_source(PROGRAM, "spans.cxx")
    assert capsys.readouterr().out == ("2: 1 2\n2: 3 4\ntotal 4\n1 2\n3 1\n99 2\n99 1 1 1\n0 1\n")


#: A vector a lambda's deduced return type made: the translation cannot name its type, yet
#: ``&(values[0]) + n`` is still pointer arithmetic into the vector and the span reads it.
LAMBDA_PROGRAM = r"""
#include <cstdio>
#include <span>
#include <vector>
void spans_lambda() {
   auto make = [](int n) { return std::vector<double>{1.0, 2.0, 3.0, 4.0}; };
   auto values = make(4);
   std::vector<std::span<const double>> batch;
   batch.emplace_back(&(values[1]), &(values[1]) + 3);
   std::span<double> part(&(values[0]) + 1, &(values[0]) + 3);
   part[0] = 9.0;
   printf("%zu: %g %g\n", part.size(), part[0], part[1]);
   printf("%zu: %g %g\n", batch[0].size(), batch[0][1], batch[0][2]);
}
"""


def test_a_vector_a_deduced_lambda_returned_still_moves_its_elements_pointers(capsys) -> None:
    run_source(LAMBDA_PROGRAM, "spans_lambda.cxx")
    assert capsys.readouterr().out == "2: 9 3\n3: 3 4\n"


def test_a_vector_of_spans_is_a_known_element_type() -> None:
    span = containers.std.span
    assert containers.element_type("std::span<double>") is span
    assert containers.element_type(span) is span
    assert containers.std.vector["std::span<double>"]().element is span


def test_a_vector_pointer_moves_along_the_vector_and_keeps_it() -> None:
    values = containers.std.vector["double"]([1.0, 2.0, 3.0, 4.0])
    start = ItemRef(values, 0)
    second = pointer_moved(start, 1)
    assert isinstance(second, ItemRef) and second.container is values and second.key == 1
    assert second.value == 2.0
    assert pointer_diff(second, start) == 1
    assert pointer_order(start, second) == -1 and pointer_order(second, start) == 1
    assert same_pointer(second, ItemRef(values, 1)) and not same_pointer(second, start)
    other = containers.std.vector["double"]([1.0])
    with pytest.raises(ValueError, match="different arrays"):
        pointer_diff(ItemRef(other, 0), start)


def test_a_span_of_two_vector_pointers_spans_the_elements_between() -> None:
    values = containers.std.vector["double"]([1.0, 2.0, 3.0, 4.0])
    part = containers.std.span["double"](ItemRef(values, 1), ItemRef(values, 3))
    assert part.size() == 2 and list(part) == [2.0, 3.0]
    assert part.front() == 2.0 and part[1] == 3.0
    assert part.end() - part.begin() == 2
    part[0] = 9.0
    assert values[1] == 9.0
    assert list(containers.std.span["int"](range(4)[1:], range(4)[3:])) == [1, 2]


def test_a_count_given_as_a_float_is_still_a_count() -> None:
    view = containers.std.span["double"]([1.0, 2.0, 3.0], float(2))
    assert view.size() == 2 and list(view) == [1.0, 2.0]
