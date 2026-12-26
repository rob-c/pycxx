"""A library's dialect of C++: its typedefs, classes, macros, host and hooks, said as data.

``Lab`` is a made-up library whose programs use ``Real`` for ``double``, name
classes ``LabSomething`` without declaring them, predefine ``LAB_VERSION``,
define ``METRES`` in ``lab/units.h`` and have ``Lab::Format``, which builds a
string. Its dialect says all that; the translator, which knows nothing of it,
then reads such a program and runs it against the library's namespace.
"""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pycxx import (
    Dialect,
    Prelude,
    Refusal,
    active,
    run_program,
    run_source,
    translate,
    using,
)
from pycxx import runtime as plain
from pycxx.base import P
from pycxx.ctype import CType, canonical
from pycxx.cursor import looks_like_type
from pycxx.nodes import Literal
from pycxx.runtime.namespace import HostNamespace


class LabHist:
    """The library's one class: a list of what is filled into it."""

    def __init__(self, name: str) -> None:
        self.name, self.entries = name, []

    def Fill(self, value: float) -> None:
        self.entries.append(value)

    def Entries(self) -> int:
        return len(self.entries)


#: The library's namespace, as its host finds names in it.
LIBRARY = types.SimpleNamespace(LabHist=LabHist, Format=lambda *a: "unused")

#: What the hooks saw, test by test.
SEEN: list[Any] = []


def _formatted(emitter: Any, func: Any, node: Any) -> tuple[str, int] | None:
    """``Lab::Format(fmt, ...)``: C's formatting, as the library's ``Format`` does it."""
    if func.parts != ["Lab", "Format"]:
        return None
    return f"cformat({emitter.arguments(node)})", P.POSTFIX


def _counted(emitter: Any, node: Any, decl: Any, turns: str) -> bool:
    SEEN.append(("counted", decl.name, turns))
    return False


def _ranged(emitter: Any, node: Any) -> bool:
    SEEN.append(("ranged", node.decl.name))
    return False


def _changed(emitter: Any, owner: Any, target: str, name: str, args: list[str]) -> str | None:
    return f"{target} = {args[0]}" if name == "Reset" else None


@contextmanager
def _session() -> Iterator[None]:
    SEEN.append("session")
    yield


HOST = HostNamespace(lambda: LIBRARY)

#: A macro of the library's header a translation refuses wherever it is used.
REFUSED = {"FURLONGS": "FURLONGS, a unit no lab measures in, is not translated"}

LAB = Dialect(
    name="lab",
    translator="lab-translator",
    typedefs={"Real": "double"},
    class_pattern=re.compile(r"^Lab[A-Z]\w*$"),
    type_namespaces=frozenset({"Lab"}),
    predefined="#define LAB_VERSION 3\n",
    preludes={"lab/units.h": Prelude("#define METRES(x) (x)\n", "METRES", REFUSED)},
    host="LAB",
    host_namespace="Lab",
    runtime="lab_runtime",
    runtime_names=frozenset(plain.__all__) | {"LAB"},
    host_object=HOST,
    calls={"Format": _formatted},
    call_classes=frozenset({"Lab"}),
    member_statement=_changed,
    counted_loop=_counted,
    range_loop=_ranged,
    spelling=lambda returns: returns.name if returns.name == "int" else None,
    shown=lambda value, spelled: f"({spelled}) {value}",
    status=lambda value, spelled: 0,
    session=_session,
)

PROGRAM = r"""
#include "lab/units.h"
#include "lab/units.h"

int filled() {
   LabHist h("h");
   Real step = METRES(0.5);
   for (int i = 0; i < LAB_VERSION; ++i) h.Fill(i * step);
   std::vector<int> more{4};
   for (int m : more) h.Fill(m);
   const char *text = Lab::Format("%d entries", 4);
   printf("%s\n", text);
   Real kept = 1;
   kept.Reset(2.5);
   return h.Entries();
}
"""


@pytest.fixture(autouse=True)
def _lab_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The library's runtime: plain C++'s, and its host as ``LAB``."""
    module = types.ModuleType("lab_runtime")
    module.__dict__.update({name: getattr(plain, name) for name in plain.__all__}, LAB=HOST)
    monkeypatch.setitem(sys.modules, "lab_runtime", module)
    SEEN.clear()
    yield


def test_the_dialect_says_what_its_names_are_and_plain_cpp_does_not() -> None:
    assert canonical("Real") == "Real" and not looks_like_type(["LabHist"], set())
    with using(LAB):
        assert active() is LAB
        assert canonical("Real") == "double" and canonical("size_t") == "unsigned long"
        assert looks_like_type(["LabHist"], set()) and looks_like_type(["Lab", "Axis"], set())


def test_a_program_in_the_dialect_reads_as_the_library_says(tmp_path) -> None:
    python = translate(PROGRAM, "filled.cxx", LAB)
    assert python.startswith("# Translated from filled.cxx by lab-translator.")
    assert "from lab_runtime import *" in python
    assert "h = LAB.LabHist('h')" in python
    assert "step = 0.5" in python and "range(0, 3)" in python
    assert "text = cformat('%d entries', 4)" in python
    assert "kept = 2.5" in python
    assert SEEN == [("counted", "i", "range(0, 3)"), ("ranged", "m")]


def test_a_program_in_the_dialect_runs_against_the_librarys_namespace(tmp_path, capsys) -> None:
    path = tmp_path / "filled.cxx"
    path.write_text(PROGRAM)
    assert run_program([path], dialect=LAB, use_cache=False) == 0
    assert capsys.readouterr().out == "4 entries\n(int) 4\n"
    assert "session" in SEEN


def test_a_run_may_look_names_up_in_another_namespace_than_the_hosts() -> None:
    other = types.SimpleNamespace(LabHist=lambda name: types.SimpleNamespace(name=name * 2))
    source = "const char *named() { LabHist h(\"ab\"); return h.name; }\n"
    assert run_source(source, "named.cxx", dialect=LAB, namespace=other) == "abab"


def test_the_address_of_an_undeclared_name_is_as_the_library_writes_it() -> None:
    """A name the program does not declare may be a variable an earlier program left, and only
    the library knows it; where it says nothing, and in plain C++, the name is an object."""
    asked = replace(LAB, undeclared_address=lambda emitter, name:
                    f"where_is({name.last!r})" if name.last == "n" else None)  # fmt: skip
    source = "void f() { int got = take(&n) + take(&other); }\n"
    assert "take(where_is('n'))" in translate(source, "f.cxx", asked)
    assert "take(LAB.other)" in translate(source, "f.cxx", asked)
    assert "take(LAB.n)" in translate(source, "f.cxx", LAB)


def test_plain_cpp_neither_knows_the_librarys_names_nor_prints_an_entrys_value(
    tmp_path, capsys
) -> None:
    path = tmp_path / "seven.cxx"
    path.write_text("int seven() { return 7; }\n")
    assert run_program([path], use_cache=False) == 7
    assert capsys.readouterr().out == ""
    assert "CXX.LabHist" in translate("void f() { LabHist h; }")


def test_cached_translations_are_kept_apart_by_dialect(tmp_path) -> None:
    from pycxx import cache

    assert cache.key("int f();", "f.cxx", LAB) != cache.key("int f();", "f.cxx")
    assert Path(cache.directory()).parent == tmp_path


def test_a_translation_is_made_again_when_the_runtime_has_a_name_it_had_not() -> None:
    """A name the runtime lacks is looked for in the library, and found there no more once the
    runtime has one: a translation kept from before would go on asking the library."""
    from pycxx import cache

    more = replace(LAB, runtime_names=LAB.runtime_names | {"Note"})
    assert cache.key("", "a.C", LAB) == cache.key("", "a.C", replace(LAB))
    assert cache.key("", "a.C", LAB) != cache.key("", "a.C", more)


def test_a_macro_the_dialect_refuses_is_defined_and_refused_where_it_is_used() -> None:
    source = '#include "lab/units.h"\n#ifdef FURLONGS\nint f() { return FURLONGS(2); }\n#endif\n'
    with pytest.raises(Refusal, match="FURLONGS, a unit no lab measures in"):
        translate(source, "t.cxx", dialect=LAB)


def test_has_include_finds_the_files_beside_a_program_and_the_headers_its_library_has(tmp_path):
    """``__has_include("header")``: a library's headers are not files here, so it is asked."""
    (tmp_path / "beside.h").write_text("")
    source = tmp_path / "t.cxx"
    asked = [f'#if __has_include("{name}")\n{name.partition(".")[0]}_found = 1;\n#endif'
             for name in ("beside.h", "LabBench.h", "LabChair.h")]  # fmt: skip
    text = "\n".join(["int f() {", "int beside_found = 0, LabBench_found = 0, LabChair_found = 0;",
                      *asked, "return beside_found + 10*LabBench_found + 100*LabChair_found;", "}"])
    source.write_text(text)
    furnished = replace(LAB, has_header=lambda header: header == "LabBench.h")
    for dialect, found in ((furnished, 11), (LAB, 1)):
        module: dict[str, Any] = {}
        exec(translate(text, str(source), dialect=dialect), module)
        assert module["f"]() == found


# -- what a library template's member aliases stand for ------------------------------------


def _members(name: str, args: list[Any]) -> dict[str, Any] | None:
    """``LabBox<double>::Scalar_t`` is a ``double``, ``::Matrix_t`` a ``LabMatrix<double>``."""
    if name != "LabBox":
        return None
    kind = args[0] if args and isinstance(args[0], CType) else CType("double")
    return {"Scalar_t": kind, "Matrix_t": CType("LabMatrix", args=[kind])}


def _cooked(name: str, args: list[Any]) -> dict[str, Any] | None:
    """A member alias of a class of the library's that is itself no type here."""
    return {"LabBox": {"Scalar_t": "not a type"}}.get(name)


TEMPLATED = Dialect(**{
    **{field: getattr(LAB, field) for field in LAB.__dataclass_fields__},
    "name": "lab-templated",
    "templates": frozenset({"LabBox"}),
    "member_types": _members,
    "number_filled": frozenset({"LabMatrix"}),
})

ALIASED = Dialect(**{**{field: getattr(LAB, field) for field in LAB.__dataclass_fields__},
                     "name": "lab-aliased", "templates": frozenset({"LabBox"}),
                     "member_types": _cooked})  # fmt: skip


def test_a_library_templates_member_aliases_are_the_types_the_dialect_says() -> None:
    source = """
    template <typename A>
    auto made(size_t n) -> typename A::Scalar_t {
       using Matrix_t = typename A::Matrix_t;
       Matrix_t m(n, n);
       typename A::Scalar_t half = 0.5;
       return half;
    }
    double f() { return made<LabBox<double>>(2); }
    """
    python = translate(source, "made.cxx", TEMPLATED)
    assert "LAB.LabMatrix['double'](n, n)" in python
    assert "half = 0.5" in python


def test_a_member_alias_the_dialect_names_no_type_for_is_left_to_the_library() -> None:
    """A name the dialect does not know a type for is the library's, spelled as it was."""
    assert "LAB.Thing.Scalar_t()" in translate(
        "void g() { Thing::Scalar_t x; }", "g.cxx", ALIASED)
    # what the dialect answers with and says is no type is left to the library too
    assert "LAB.LabBox.Scalar_t()" in translate(
        "void g() { LabBox<double>::Scalar_t x; }", "g.cxx", ALIASED)


def test_a_library_templates_member_is_reached_through_the_instance_of_its_arguments() -> None:
    assert "LAB.LabBox['double'].Ticks(3)" in translate(
        "void f() { LabBox<double>::Ticks(3); }", "f.cxx", TEMPLATED)
    aliased = "void f() { using Arch = LabBox<double>; Arch::Ticks(3); }"
    assert "LAB.LabBox['double'].Ticks(3)" in translate(aliased, "f.cxx", TEMPLATED)


def test_a_store_of_a_number_into_a_matrix_of_the_dialects_fills_it() -> None:
    source = """
    void f() {
       LabMatrix<double> m(2, 2);
       m = 1.0;
       LabMatrix<double> other(2, 2);
       m = other;
    }
    """
    python = translate(source, "f.cxx", TEMPLATED)
    assert "assign_into(m, 1.0)" in python
    # another matrix is the copy C++ makes of it, which is no number's store
    assert "m = value_copy(other)" in python


def test_a_function_templates_reference_parameter_is_a_cell_the_caller_gives_back() -> None:
    source = """
    template <typename T> void bump(T &e) { e += 1; }
    int f() { double x = 1.5; bump(x); return (int) x; }
    """
    python = translate(source, "f.cxx")
    assert "def bump__double(e):\n    e.value += 1" in python
    assert "written_after(bump__double(ref_1 := Cell(x)), x := ref_1.value)" in python



HOLDING = Dialect(**{
    **{field: getattr(LAB, field) for field in LAB.__dataclass_fields__},
    "name": "lab-holding",
    "templates": frozenset({"LabResult"}),
    "held_results": frozenset({"LabResult"}),
})


def test_a_held_result_says_itself_whether_it_is_null() -> None:
    """``LabResult<T> r; r == nullptr`` is the class's ``operator==``: a result made with
    nothing to hold is an object, which ``is None`` could never find null."""
    source = """
    bool f(LabResult<double> r, LabResult<double> *p, LabHist *h) {
       return r == nullptr || nullptr != r || p == nullptr || h != nullptr;
    }
    """
    python = translate(source, "f.cxx", HOLDING)
    assert "r == None" in python and "r != None" in python
    assert "p is None" in python and "h is not None" in python  # pointers are as they were
    assert "r is None" in translate(source, "f.cxx", TEMPLATED)  # and so is any other class


ADDRESSED = Dialect(**{
    **{field: getattr(LAB, field) for field in LAB.__dataclass_fields__},
    "name": "lab-addressed",
    "addresses": frozenset({"Run"}),
})


def test_a_method_that_may_answer_an_address_is_read_as_one() -> None:
    """``long p = lab->Run("&x")``: what ran the line answers a number or a pointer, and only
    the methods a library names are asked which it was."""
    source = """
    void f(LabHist *h) {
       long p = h->Run("&x"); unsigned long q = h->Run("&x"); long n = h->Entries();
       p = h->Run("1+1"); long m = Run(1);
    }
    """
    python = translate(source, "f.cxx", ADDRESSED)
    assert "p = integer_cast(h.Run('&x'))" in python and "p = integer_cast(h.Run('1+1'))" in python
    assert "q = u64(integer_cast(h.Run('&x')))" in python
    assert "n = int(h.Entries())" in python and python.count("integer_cast(") == 3


def test_an_object_becomes_a_whole_number_by_the_operator_its_class_has() -> None:
    """A class is stored into an integer by whichever conversion it declares, cut to the
    integer's width after; with none, C++ refuses it and so does the translation."""
    classes = """
    struct W { int n; operator int() const { return n; } };
    struct D { double d; operator double() const { return d; } };
    struct B { bool b; operator bool() const { return b; } };
    struct N { int n; };
    """
    python = translate(
        classes + "void f(W w, D d, B b) { long i = w; short j = d; int k = b; }", "f.cxx", LAB
    )
    assert "i = int(w)" in python and "j = i16(int(float(d)))" in python
    assert "k = int(bool(b))" in python
    with pytest.raises(Refusal, match="a conversion of N to long"):
        translate(classes + "void f(N n) { long i = n; }", "f.cxx", LAB)
def test_a_string_class_given_what_a_library_answers_is_made_of_it() -> None:
    """``s = h->Label()`` keeps ``s`` the class it was declared: what the library answers with
    may be a plain string, or another of the class that C++ copies."""
    source = "void f(LabHist *h) { LabText s = h->Label(); s = h->Title(); s = \"x\"; s.Cut(1); }"
    texts = Dialect(**{
        **{field: getattr(LAB, field) for field in LAB.__dataclass_fields__},
        "name": "lab-texts", "string_classes": frozenset({"LabText"}),
    })  # fmt: skip
    python = translate(source, "f.cxx", texts)
    assert "s = LAB.LabText(h.Title())" in python
    assert "s = LAB.LabText('x')" in python


def test_a_function_the_library_s_classes_have_too_is_the_object_s_own_in_a_method() -> None:
    """C++ looks in the class before the namespace, unless it is told to with ``::``; a class
    that is not the library's, and a static method, have none of the library's members."""
    source = """
    class Mine : public LabHist { public: void own() { Note(1); }
       void free() { ::Note(2); } static void none() { Note(3); } };
    class Plain { public: void go() { Note(4); } };
    """
    noting = replace(LAB, runtime_names=LAB.runtime_names | {"Note"})
    told = translate(source, dialect=replace(noting, member_functions=frozenset({"Note"})))
    assert "getattr(self, 'Note', Note)(1)" in told
    assert told.count("getattr(") == 1
    assert "getattr(" not in translate(source, dialect=noting)


def _printed(emitter: Any, func: Any, node: Any) -> tuple[str, int] | None:
    """``h->Print(1)``: what the library's own object cannot answer, written by the dialect."""
    if func.name != "Print":
        return None
    return f"printed({emitter.arguments(node)})", P.POSTFIX


def test_a_method_call_the_dialect_writes_itself_is_not_the_library_object_s() -> None:
    """A method whose answer is not the library object's - ROOT's ``gInterpreter->ToString``,
    which prints a value rather than asking the interpreter - is a hook of the dialect's, by
    the method's name, as a function of the library's is by its own."""
    source = "int f(LabHist *h) { return h->Print(1); }"
    written = replace(LAB, member_calls={"Print": _printed})
    assert "printed(1)" in translate(source, "p.cxx", written)
    assert "print" not in translate(source, "p.cxx", LAB).split("def f")[1]


def test_a_host_may_write_a_do_loop_its_own_way() -> None:
    def once(emitter: Any, node: Any) -> bool:
        if isinstance(node.cond, Literal):
            return False
        emitter.out.line("again = False", node.where)
        return True

    source = "void f(int n) { do n--; while (n > 0); do n++; while (0); }"
    with using(replace(Dialect(), do_loop=once)):
        made = translate(source)
    assert "    again = False\n" in made and "n -= 1" not in made and "n += 1" in made


def test_a_dialect_can_mark_the_objects_new_builds() -> None:
    source = "struct S {};\nvoid f() { S *p = new S(); }"
    plain = translate(source, "t.C")
    marked = translate(source, "t.C", dialect=replace(Dialect(), new_wrapper="heap_object"))
    assert "heap_object(S())" not in plain
    assert "p = heap_object(S())" in marked


def test_an_assignment_expression_is_worth_the_object_it_filled() -> None:
    dialect = replace(
        Dialect(),
        assigned_pattern=re.compile(r"^S$"),
        class_pattern=re.compile(r"^S$"),
    )
    source = "struct S {};\nvoid f(S& s) { S *p = new S(s = 3); }"
    written = translate(source, "t.C", dialect=dialect)
    assert "(assign_into(s, 3), s)[1]" in written
