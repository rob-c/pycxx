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


def test_a_dereferenced_string_pointer_is_the_text_and_is_given_back(capsys) -> None:
    """``fill(*val, seed)`` of a ``std::string *val`` writes through the string ``val`` points
    at, and a ``std::string`` is the text itself here - so ``*val`` is ``val``, not element 0
    of it, which is the character a ``str`` has no room to write. The cell carries the text
    across the call and the variable it came from takes it back.

    ROOT's own ``roottest/root/io/newstl`` fills a ``ROOT::RVec<std::string*>`` this way, and
    the template's ``T &`` hides which overload writes."""
    source = r"""
    #include <cstdio>
    #include <string>
    template <class T>
    void fill(T &filled, unsigned int seed) { filled.clear(); }
    void fill(std::string &filled, unsigned int seed) { filled = "written"; }
    std::string *make() { return new std::string; }
    void r() {
      std::string *val = make();
      fill(*val, 3u);
      std::string out = *val;
      printf("%s\n", out.c_str());
    }
    """
    python = translate(source, "r.C")
    assert "ItemRef(val, 0)" not in python
    assert "val := ref_1.value" in python
    run_source(source, "r.C")
    assert capsys.readouterr().out == "written\n"


def test_a_dereferenced_number_pointer_is_still_its_first_element(capsys) -> None:
    """``*p`` of an ``int *`` is the number the pointer is at, which a reference to it writes
    in place: the object rule is the class's, not every pointer's."""
    source = r"""
    #include <cstdio>
    void bump(int &value) { value += 1; }
    void r() {
      int *p = new int;
      *p = 4;
      bump(*p);
      printf("%d\n", *p);
    }
    """
    python = translate(source, "r.C")
    assert "written_after(bump(ref_1 := Cell(p[0])), set_item(p, 0, ref_1.value))" in python
    run_source(source, "r.C")
    assert capsys.readouterr().out == "5\n"


def test_a_reference_position_is_taken_from_every_overload_that_could_run(capsys) -> None:
    """``put(value, 1u)`` of an ``int`` is ``put(int &, unsigned)``, which the ``const
    std::string &`` twin declared before it is the same call as until the argument's type
    picks one. The positions a call writes through are every candidate's, or the first
    declaration - a ``const`` one that writes nothing - would hide the cell the write needs:
    the variable would be passed by value and the callee's ``value = 5`` would reach nothing."""
    source = r"""
    #include <cstdio>
    #include <string>
    void put(const std::string &text, unsigned int seed) { (void)text; (void)seed; }
    void put(int &value, unsigned int seed) { (void)seed; value = 5; }
    void r() {
      int value = 0;
      put(value, 1u);
      printf("%d\n", value);
    }
    """
    python = translate(source, "r.C")
    assert "value = Cell(0, 'int')" in python
    run_source(source, "r.C")
    assert capsys.readouterr().out == "5\n"


def test_an_rvalue_reference_parameter_is_the_value_and_never_a_cell(capsys) -> None:
    """``std::string &&name`` binds to a temporary, so nothing is written back through it and
    the runtime hands over the string itself. ROOT's ``VectorisedPDFTests.cxx`` writes
    ``PDFTest(std::string &&name, std::size_t nEvt) : _name(name)``, whose cell answered
    ``'str' object has no attribute 'value'``; the ``std::string &`` beside it keeps its cell."""
    source = r"""
    #include <cstdio>
    #include <string>
    void bump(std::string &name) { name += "!"; }
    void take(std::string &&name) { printf("%s\n", name.c_str()); }
    void r() {
      std::string s = "hi";
      bump(s);
      take(std::move(s));
      printf("%s\n", s.c_str());
    }
    """
    python = translate(source, "r.C")
    assert "def take(name):\n    printf('%s\\n', cstr(name))" in python
    assert "name.value += '!'" in python
    run_source(source, "r.C")
    assert capsys.readouterr().out == "hi!\nhi!\n"
