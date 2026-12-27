"""Plain C++ programs translate and run with the translator alone: no ROOT, no library past std."""

from __future__ import annotations

from pathlib import Path

import pytest

from pycxx import (
    CXX,
    MacroError,
    Unsupported,
    active,
    run_line,
    run_program,
    run_source,
    translate,
    translate_file,
)
from pycxx.errors import NothingToRun
from pycxx.runtime import CXX as HOST
from pycxx.runtime import deref, user_literal
from pycxx.runtime.namespace import EMPTY, HostNamespace

#: A program of the kind the translator is built for: the standard headers, a class template,
#: a free function overloaded, a map, integer division, and ``<cmath>``.
PROGRAM = r"""
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

template <typename T>
class Box {
public:
   explicit Box(T value) { fValue = value; }
   T get() const { return fValue; }
private:
   T fValue;
};

int half(int n) { return n / 2; }
double half(double x) { return x / 2; }

int main(int argc, char **argv) {
   std::vector<int> numbers{3, 1, 4, 1, 5};
   int total = 0;
   for (int n : numbers) total += n;
   std::map<std::string, int> counts;
   counts["three"] = 3;
   Box<double> box(2.0);
   std::cout << total << " " << half(7) << " " << half(7.0) << " " << counts["three"] << " "
             << std::sqrt(box.get() * 8) << " " << argc << std::endl;
   printf("%s\n", argv[0]);
   return total % 7;
}
"""


def _written(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_a_plain_program_translates_into_python_that_finds_std_through_its_own_host() -> None:
    python = translate(PROGRAM, "numbers.cxx")
    assert python.startswith("# Translated from numbers.cxx by pycxx.")
    assert "from pycxx.runtime import *" in python
    assert "CXX.std.map" in python and "ROOT" not in python
    assert "idiv(n, 2)" in python


def test_a_plain_program_runs_from_main_with_its_command_line(tmp_path, capsys) -> None:
    path = _written(tmp_path, "numbers.cxx", PROGRAM)
    assert run_program([path], argv=["numbers", "--flag"], use_cache=False) == 14 % 7
    assert capsys.readouterr().out == "14 3 3.5 3 4 2\nnumbers\n"


def test_a_cached_translation_runs_the_same_the_second_time(tmp_path, capsys) -> None:
    path = _written(tmp_path, "numbers.cxx", PROGRAM)
    assert run_program([path]) == run_program([path]) == 0
    assert capsys.readouterr().out.count("14 3 3.5 3 4 1\n") == 2


def test_a_file_translates_with_its_local_headers_read_in(tmp_path) -> None:
    _written(tmp_path, "twice.h", "int twice(int n) { return 2 * n; }\n")
    path = _written(tmp_path, "use.cxx", '#include "twice.h"\nint use() { return twice(4); }\n')
    python = translate_file(path)
    assert "def twice(n):" in python and "def use():" in python


def test_an_entry_function_named_like_the_file_runs_and_its_value_is_the_status(
    tmp_path, capsys
) -> None:
    path = _written(tmp_path, "seven.cxx", "int seven() { return 7; }\n")
    assert run_program([path], use_cache=False) == 7
    assert capsys.readouterr().out == ""
    other = _written(tmp_path, "text.cxx", 'const char *text() { return "x"; }\n')
    assert run_program([other], use_cache=False) == 0


def test_a_program_whose_function_named_like_its_file_takes_arguments_starts_at_main(
    tmp_path, capsys
) -> None:
    path = _written(tmp_path, "demo.cxx", "int demo(int n) { return n; }\n"
                    "int main() { return demo(3); }\n")
    assert run_program([path], use_cache=False) == 3
    assert run_program([path], (5,), use_cache=False) == 5
    defaulted = _written(tmp_path, "opt.cxx", "int opt(int n = 4) { return n; }\n"
                         "int main() { return 9; }\n")
    assert run_program([defaulted], use_cache=False) == 4


def test_a_using_declaration_brings_a_qualified_name_in_and_a_class_keeps_its_own() -> None:
    python = translate(
        "using ::lib::Thing;\nusing typename lib::inner::Box;\nnamespace fs = lib::files;\n"
        "using lib::~Gone;\n"
        "struct B { void f(); };\nstruct D : B { using B::f; void g() { f(); } };\n"
        "int use() { int Box = 1; Thing t(Box); fs::open(); return Thing::count; }\n",
        "use.cxx")
    assert "CXX.lib.Thing(Box)" in python and "CXX.lib.Thing.count" in python
    assert "CXX.lib.files.open()" in python and "self.f()" in python


def test_a_source_hands_back_its_names_or_its_entrys_value() -> None:
    names = run_source("int square(int n) { return n * n; }\n", "square.cxx", call=False)
    assert names["square"](5) == 25
    assert run_source("int square(int n) { return n * n; }\n", "square.cxx", (6,)) == 36
    assert run_source("void nothing() {}\n", "other.cxx") is None


def test_a_line_runs_at_once_and_hands_back_the_value_of_one_expression() -> None:
    run_source("int add(int a, int b) { return a + b; }\n", "add.cxx", call=False)
    assert run_line("add(2, 3)") == 5
    assert run_line("int unused = 4") is None
    assert run_line("7 / 2;") == 3


def test_a_program_failing_as_it_runs_fails_at_its_cpp_line() -> None:
    source = "int fail() {\n  std::vector<int> v;\n  return v.at(3);\n}\n"
    with pytest.raises(MacroError, match=r"fail.cxx:3"):
        run_source(source, "fail.cxx")


def test_the_host_finds_the_standard_library_and_nothing_a_program_did_not_declare() -> None:
    assert active() is CXX and CXX.host_object is HOST
    assert HOST.std.vector is HOST.std.vector
    assert HOST.namespace() is EMPTY
    with pytest.raises(AttributeError):
        HOST.Undeclared  # noqa: B018
    with HOST.bind(type("Names", (), {"answer": 42})):
        assert HOST.answer == 42


def test_a_global_that_stands_for_another_is_told_what_to_stand_for_when_assigned() -> None:
    told: list[int] = []

    class StandIn:
        def __assign__(self, value: int) -> None:
            told.append(value)

    library = type("Library", (), {"current": StandIn(), "plain": 1})
    host = HostNamespace(lambda: library)
    host.current = 7
    host.plain = 2
    assert told == [7] and isinstance(library.current, StandIn) and library.plain == 2


def test_a_host_may_look_in_namespaces_a_program_uses_unqualified() -> None:
    library = type("Library", (), {"inner": type("Inner", (), {"found": len})})
    host = HostNamespace(lambda: library, ("inner", "missing.deeper"))
    assert host.found is len and host.found is len


def test_the_runtime_reads_through_a_pointer_and_makes_the_standard_literals() -> None:
    assert deref([7, 8]) == 7
    assert user_literal("ms", 250).total_seconds() == 0.25
    with pytest.raises(Unsupported, match=r'operator""_furlong'):
        user_literal("_furlong", 1)


#: A class with a converting constructor and assignment from a pointer, as a persistent
#: reference has: ``Ref r = p`` and ``r = p`` build one, they never make ``r`` the pointer.
POINTED = r"""
struct Thing { int value; };

class Ref {
public:
   Ref(Thing *p = nullptr) : fValue(p ? p->value : -1) {}
   int get() const { return fValue; }
private:
   int fValue;
};

int pointed() {
   Thing *t = new Thing{7};
   Thing *u = new Thing{5};
   Ref a = t;
   Ref b;
   b = u;
   return a.get() * 10 + b.get();
}
"""


def test_an_object_initialised_or_assigned_from_a_pointer_is_built_from_it() -> None:
    assert run_source(POINTED, "pointed.cxx") == 75


#: A method called through its own class, as ``TJsonEx1::Init()`` in a derived class's
#: ``Init()`` is: C++ calls it on the object, which the call has to hand over, and a static
#: member named the same way takes no object at all.
QUALIFIED = r"""
#include <cstdio>

class Base {
public:
   int n = 0;
   void Init() { n = n + 1; }
   static int Doubled(int k) { return 2 * k; }
   int Called() { return Base::Doubled(n); }
};

class Derived : public Base {
public:
   void Init() { Base::Init(); Base::Init(); }
};

void qualified() {
   Derived d;
   d.Init();
   printf("%d %d\n", d.n, d.Called());
}
"""


def test_a_member_function_named_through_its_class_is_called_on_the_object(
        capsys: pytest.CaptureFixture[str]) -> None:
    """``Base::Init()`` in a method is ``Base.Init(self)``: ``Base.Init()`` loses the object."""
    run_source(QUALIFIED, "qualified.cxx")
    assert capsys.readouterr().out == "2 4\n"


def test_a_member_function_named_through_its_class_outside_one_is_left_to_the_class() -> None:
    """No ``this`` is an object to hand over, so the call stays the class's own - and fails
    as such, rather than with a ``self`` the code naming it never had."""
    source = "struct A { void f() {} };\nint g() { A::f(); return 0; }\n"
    assert "A.f()" in translate(source, "g.cxx", CXX)


#: A class whose second static is worked out from its first. C++ reads ``Nbins`` in the class's
#: own body, where the class's name is not bound yet - a translation that wrote
#: ``Counted.Nbins`` there would be the ``NameError`` of a class that does not exist yet.
STATIC_FROM_STATIC = r"""
struct Counted {
   static constexpr int Nbins = 5;
   static constexpr int N = Nbins + 2;
};
int statics() { return Counted::N * 10 + Counted::Nbins; }
"""


def test_a_static_worked_out_from_another_static_reads_the_bodys_own_name() -> None:
    """ROOT's own ``test_TH1_SaveAs`` declares ``N = Nbins + 2``; the body's name is what runs."""
    assert "N = Nbins + 2" in translate(STATIC_FROM_STATIC, "statics.cxx", CXX)
    assert run_source(STATIC_FROM_STATIC, "statics.cxx") == 75


#: An early global constructor reads a later object's field and a later scalar, as ROOT's
#: ``TBench.cxx`` updates ``hitCount.count`` from ``THit::THit()`` before ``hitCount`` is built.
FORWARD_GLOBALS = r"""
#include <cstdio>

struct Counter {
   int count;
   Counter() : count(0) {}
};

struct Early {
   Early() {
      later.count += 1;
      later.count += 2;
      printf("early %d %d\n", later.count, later_number);
   }
};

Early early;
Counter later;
int later_number = 7;

int main() {
   printf("main %d %d\n", later.count, later_number);
   return 0;
}
"""


def test_a_global_constructor_reads_globals_declared_below_it(
        capsys: pytest.CaptureFixture[str]) -> None:
    """Static storage is zero-initialised before dynamic initialisation; the later object is
    only built at its declaration, after the early constructor has seen its zero fields."""
    run_source(FORWARD_GLOBALS, "main.cxx")
    assert capsys.readouterr().out == "early 3 0\nmain 0 7\n"


def test_a_program_that_defines_nothing_to_start_it_by_says_so(tmp_path: Path) -> None:
    path = tmp_path / "library.cxx"
    path.write_text("int helper() { return 3; }\n", encoding="utf-8")
    with pytest.raises(NothingToRun, match=r"library\.cxx has nothing to run"):
        run_program([path], use_cache=False)
