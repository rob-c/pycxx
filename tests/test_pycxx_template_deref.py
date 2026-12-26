"""A function template's untyped iterator parameter is dereferenced at run time."""

from __future__ import annotations

from pycxx import run_source


def test_a_template_functions_iterator_dereference_reads_through_the_iterator() -> None:
    source = """
#include <vector>
struct Sum {
    double total = 0;
    void Add(double x) { total += x; }
};
template <class It>
void SumAll(Sum &s, It begin, It end) {
    for (auto it = begin; it != end; ++it) s.Add(*it);
}
double TemplateDeref() {
    std::vector<double> v{1.0, 2.0, 3.0};
    Sum s;
    SumAll(s, v.begin(), v.end());
    return s.total;
}
"""
    assert run_source(source, "TemplateDeref.cxx") == 6.0
