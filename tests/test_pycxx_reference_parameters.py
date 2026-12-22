"""A reference parameter, carried through a template and the overload it calls.

C++ hands a ``T &value`` parameter on to another reference parameter as the reference it
is, so what the callee writes is what the caller's variable sees.  A template that passes
one on is written once for every ``T``, so its own body cannot say whether ``value`` is a
cell - the instance's substitution does, and so does the declaration the instance's call
picks, which C++ ranks before the template it would otherwise deduce.
"""

from __future__ import annotations

from pycxx import run_source, translate


def test_a_template_parameter_passed_on_as_a_reference_reaches_the_callee(capsys) -> None:
    """``increment__float`` hands ``value`` over, not ``value.value``, and to ``rollover``'s
    ``float &`` itself: the four cases of ROOT's ``BulkApiMultiple`` that read a ``float``
    or a ``double`` branch stopped at ``'float' object has no attribute 'value'`` for it.

    The template is declared first, as ROOT's own ``BulkApiMultiple.cxx`` declares it: the
    set of declarations a call is measured against then begins with one whose ``T &`` says
    nothing, and the ``float &`` that C++ means comes after it."""
    source = r"""
    #include <cstdio>
    template <typename T>
    bool rollover(long, T &) { return false; }
    bool rollover(long, float &value) { value = 5.f; return true; }
    bool rollover(long, double &value) { value = 6.; return true; }
    template <typename T>
    void increment(long ev, T &value) { if (!rollover(ev, value)) ++value; }
    void r() {
      float f = 0.f;
      increment(0, f);
      printf("%f\n", f);
    }
    """
    python = translate(source, "r.C")
    assert "def increment__float(ev, value):\n    if not rollover__2(ev, value):" in python
    run_source(source, "r.C")
    assert capsys.readouterr().out == "5.000000\n"


def test_a_cell_is_ranked_by_the_number_it_holds_and_not_as_an_object(capsys) -> None:
    """``increment(ev, bool_cell)`` is ``increment(Long64_t, bool &)``, whose ``value = !value``
    is what flips the flag: the template's ``T &`` takes any object, so a cell matched it
    first and the read never matched the write."""
    source = r"""
    #include <cstdio>
    void increment(long, bool &value) { value = !value; }
    template <typename T>
    void increment(long ev, T &value) { (void)ev; ++value; }
    void b() {
      bool flag = false;
      for (long i = 0; i < 5; ++i) increment(i, flag);
      printf("%d\n", (int)flag);
    }
    """
    python = translate(source, "b.C")
    assert "value.value = not value.value" in python
    run_source(source, "b.C")
    assert capsys.readouterr().out == "1\n"
