"""A class template's static of a type its own parameter works out: ``decltype(T() - T())``.

``allowed_delta<T>::val`` has no type until ``T`` is known. The generic class keeps the name
the template wrote, deferred so the module loads; each instance builds the type the expression
has - ``int`` for ``int``, ``double`` for ``double``, a pointer's distance for ``int*``.
"""

from __future__ import annotations

from pycxx import run_source, translate

PROGRAM = r"""
#include <cstdio>

template <class T>
struct allowed_delta {
   using Delta_t = decltype (T() - T());
   static constexpr Delta_t val = Delta_t();
};

template <>
struct allowed_delta<float> {
   using Delta_t = float;
   static constexpr float val = 1E-3;
};

template <class T>
void check(T expect, T actual, typename allowed_delta<T>::Delta_t allowed = allowed_delta<T>::val) {
   auto delta = actual - expect;
   if (delta > allowed) printf("bad\n");
}

int dependent() {
   int target = 0;
   int *p = &target;
   check(1, 1);
   check(1.0, 1.0);
   check(1.0f, 1.0f);
   check(p, p);
   printf("%d %g %g\n", (int)allowed_delta<int>::val, allowed_delta<double>::val,
          allowed_delta<float>::val);
   return 0;
}
"""


def test_a_dependent_decltype_static_is_built_for_each_instance(capsys) -> None:
    """The parameter's default is put off while ``T`` is a name, and each instance has a
    scalar value of the type its expression works out - including a pointer's difference."""
    python = translate(PROGRAM, "dependent.C")
    assert "def check(expect, actual, allowed=UNGIVEN):" in python
    assert "val = unresolved_static('val', 'a dependent type', 'T')" in python
    assert "val = int(0)" in python
    assert "val = 0.0" in python
    run_source(PROGRAM, "dependent.C")
    assert capsys.readouterr().out == "0 0 0.001\n"


def test_one_cell_subtracted_from_itself_is_no_distance(capsys) -> None:
    """``&x - &x`` of one variable is two pointers into one cell, which are zero elements apart."""
    source = r"""
    #include <cstdio>
    int same() {
       int x = 3;
       int *p = &x;
       int *q = &x;
       printf("%d\n", (int)(p - q));
       return 0;
    }
    """
    python = translate(source, "same.C")
    assert "pointer_diff(p, q)" in python
    run_source(source, "same.C")
    assert capsys.readouterr().out == "0\n"
