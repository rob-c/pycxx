"""A class a namespace declares is that namespace's, wherever its name is spelled.

C++ resolves a name by the scope it is written in: inside ``namespace edm2``, ``B`` is
``edm2::B``, and a file that describes the class - a dictionary, a ROOT streamer -
carries the qualified name, which is what ``TClass`` names it by, what a checksum is
computed over and what a member's type is spelled with. The translation keeps the class
findable by its own name alone - the code inside the namespace writes ``B`` - so the
qualification lives in the layout, the one place a library that writes objects member
by member reads the C++ names from.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pycxx import run_source, translate
from pycxx.dialect import Dialect
from pycxx.runtime.namespace import CXX, DECLARED, namespace_member, open_namespace


def test_a_class_inside_a_namespace_is_that_namespace_s_in_the_layout() -> None:
    """The layout's C++ name is the qualified one, and a member spelled with the bare
    name of a class the namespace declares resolves to it - the scope rule a dictionary
    applies when it writes the member's type out."""
    python = translate(
        "namespace edm2 {\n"
        "class B { public: int x = 0; };\n"
        "class A { public: B b; std::vector<B> many; };\n"
        "}\n"
        "void holder() {}\n",
        "holder.C",
    )
    assert "_cxx_layout_ = ('edm2::B', (), (('x', 'int', '', ()),))" in python
    assert (
        "_cxx_layout_ = ('edm2::A', (), (('b', 'edm2::B', '', ()), "
        "('many', 'std::vector<edm2::B>', '', ())))"
    ) in python


def test_a_global_class_of_the_same_bare_name_is_the_one_a_global_member_means() -> None:
    """A namespace's class and a global one may share a bare name, and each is its own:
    the member of a global class written with the bare name means the global class, as
    C++'s scope rules resolve it - and as a dictionary's own description of the member
    does, the file carrying the one class the member means."""
    python = translate(
        "namespace CMS { class ClassAIns { public: int m_a; }; }\n"
        "class ClassAIns { public: int m_a; int m_c; };\n"
        "class ClassA { public: ClassAIns m_d; };\n"
        "void holder() {}\n",
        "holder.C",
    )
    assert "_cxx_layout_ = ('CMS::ClassAIns', (), (('m_a', 'int', '', ()),))" in python
    assert (
        "_cxx_layout_ = ('ClassAIns', (), "
        "(('m_a', 'int', '', ()), ('m_c', 'int', '', ())))"
    ) in python
    assert "_cxx_layout_ = ('ClassA', (), (('m_d', 'ClassAIns', '', ()),))" in python


def test_a_nested_namespace_s_path_joins_all_of_its_parts() -> None:
    """``namespace a { namespace b { ... } }`` and the one-line spelling of the same
    path give the class the same qualified name."""
    python = translate(
        "namespace a { namespace b { class Deep { public: int x = 0; }; } }\n"
        "namespace c { class Deep2 { public: a::b::Deep d; }; }\n"
        "void holder() {}\n",
        "holder.C",
    )
    assert "_cxx_layout_ = ('a::b::Deep', (), (('x', 'int', '', ()),))" in python
    assert "_cxx_layout_ = ('c::Deep2', (), (('d', 'a::b::Deep', '', ()),))" in python


def test_a_class_at_module_scope_keeps_its_own_name() -> None:
    """No namespace, no qualification: the class's name is what it always was, and a
    member of another class inside a namespace spelled with the *qualified* name keeps
    the spelling it was written with."""
    python = translate(
        "class Plain { public: int x = 0; };\n"
        "namespace edm2 { class A { public: ::Plain p; }; }\n"
        "void holder() {}\n",
        "holder.C",
    )
    assert "_cxx_layout_ = ('Plain', (), (('x', 'int', '', ()),))" in python
    assert "_cxx_layout_ = ('edm2::A', (), (('p', 'Plain', '', ()),))" in python


def test_a_class_template_inside_a_namespace_names_its_instances_qualified() -> None:
    """An instance of a template the namespace declares is the namespace's too, however
    the use spells it - the bare name inside the namespace and the qualified one
    outside both name the one class the instance is."""
    python = translate(
        "namespace edm2 {\n"
        "template <typename T> class Box { public: T value = 0; };\n"
        "class User { public: Box<int> inner; };\n"
        "}\n"
        "edm2::Box<double> outside;\n"
        "void holder() {}\n",
        "holder.C",
    )
    assert "_cxx_layout_ = ('edm2::Box<int>', (), (('value', 'int', '', ()),))" in python
    assert "_cxx_layout_ = ('edm2::Box<double>', (), (('value', 'double', '', ()),))" in python
    assert (
        "_cxx_layout_ = ('edm2::User', (), "
        "(('inner', 'edm2::Box<int>', '', ()),))"
    ) in python


def test_a_method_s_signature_keeps_the_name_the_program_wrote() -> None:
    """A method's parameter keeps the bare spelling the program gave it - the method is
    called through the class, which resolves the name itself; only the data layout,
    which a library reads to learn the C++ names, carries the qualification."""
    python = translate(
        "namespace edm2 {\n"
        "class B { public: int x = 0; };\n"
        "class A { public: int weigh(B b); };\n"
        "}\n"
        "int edm2::A::weigh(B b) { return b.x; }\n"
        "void holder() {}\n",
        "holder.C",
    )
    assert "_cxx_methods_ = (('weigh', 'int', ('B',)," in python
    assert "_cxx_layout_ = ('edm2::A', (), ())" in python


def test_the_class_stays_findable_by_its_own_name_in_the_run() -> None:
    """The code inside the namespace - a constructor naming its member's class, a
    function making one - finds the class as it always did, by the bare name."""
    value = run_source(
        "namespace edm2 {\n"
        "class B { public: int x = 5; };\n"
        "class A { public: B b; A() : b() {} };\n"
        "}\n"
        "int holder() { edm2::A a; return a.b.x; }\n",
        "holder.C",
    )
    assert value == 5
    assert isinstance(DECLARED["A"], type) and isinstance(DECLARED["B"], type)


#: A library whose C++ namespace ``Lib`` is the host itself.
LIB = Dialect(name="lib", host_namespace="Lib")

OPENED = """
#include <cstdio>
namespace Lib { namespace Mine { namespace Deep { double a; int n; }
  void f() { Deep::a = 2; Deep::n = 3; Deep::n++; Deep::a = Deep::a * Deep::n; } } }
int uses() { Lib::Mine::f(); printf("%g %d\\n", Lib::Mine::Deep::a, Lib::Mine::Deep::n);
             return 0; }
"""


def test_a_namespace_a_program_opens_in_the_hosts_own_is_made_before_it_is_written(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its variables are the host's attributes, which a function changes without a ``global``
    - which would not be Python for a name with a dot in it."""
    python = translate(OPENED, "uses.C", dialect=LIB)
    assert python.count("open_namespace(CXX, 'Mine.Deep')\n") == 1 and "global" not in python
    host = SimpleNamespace()
    run_source(OPENED, "uses.C", dialect=LIB, namespace=host)
    assert capsys.readouterr().out == "8 4\n"
    assert (host.Mine.Deep.a, host.Mine.Deep.n) == (8.0, 4)


def test_opening_a_namespace_the_host_has_leaves_what_is_in_it() -> None:
    deep = SimpleNamespace(kept=1)
    host = SimpleNamespace(Mine=SimpleNamespace(Deep=deep))
    open_namespace(host, "Mine.Deep")
    assert host.Mine.Deep is deep and deep.kept == 1
    with CXX.bind(host):
        open_namespace(CXX, "Mine.Other")
    assert vars(host.Mine.Other) == {}


def test_a_namespaces_variable_changed_inside_an_expression_is_stored_as_an_attribute() -> None:
    """``x := 1`` names a variable, and ``CXX.Mine.n`` is not one; a plain global still is."""
    source = "namespace Lib { namespace Mine { int n; } }\nint m;\nint f() { return %s; }"
    host = SimpleNamespace()
    changes = {"(Lib::Mine::n = 3) * 2": 6, "Lib::Mine::n++ + 1": 1, "++Lib::Mine::n + 1": 2}
    for change, value in changes.items():
        host.Mine = SimpleNamespace()
        assert run_source(source % change, "f.C", dialect=LIB, namespace=host) == value
    assert "(m := 3) > 2" in translate(source % "(m = 3) > 2", "f.C", dialect=LIB)
def test_a_namespace_a_program_uses_comes_before_those_the_host_has_by_itself():
    from types import SimpleNamespace

    from pycxx.runtime.namespace import HostNamespace

    library = SimpleNamespace(
        Usual=SimpleNamespace(join=lambda: "usual", only=lambda: "only"),
        Asked=SimpleNamespace(join=lambda: "asked"),
    )
    host = HostNamespace(lambda: library, used=("Usual",))
    assert host.join() == "usual"  # and remembered
    host.use("Asked")
    assert host.join() == "asked" and host.only() == "only"


def test_a_used_namespace_that_refuses_a_name_does_not_stop_the_search_for_it() -> None:
    """A library's namespace may answer a name it has not got by saying so - it knows the
    part of the library that is missing, and that answer is about that namespace only. The
    program's ``using namespace`` puts it first, so a name the runtime itself provides
    (``testing``, ``TestSupport``) is still found after it, and a name nothing has is
    refused with the sentence the namespace that knew gave."""
    from types import SimpleNamespace

    from pycxx.errors import Unsupported
    from pycxx.runtime.namespace import REFUSED, HostNamespace

    class Refusing(SimpleNamespace):
        def __getattr__(self, name: str) -> object:
            raise Unsupported(f"Lib::Asked has no {name}")

    library = SimpleNamespace(Asked=Refusing(), join=lambda: "usual")
    host = HostNamespace(lambda: library, used=(), provided={"answer": lambda: 42})
    host.use("Asked")
    assert host.answer == 42
    assert host.join() == "usual"
    with pytest.raises(Unsupported, match=r"Lib::Asked has no missing"):
        assert host.missing is not None
    assert Unsupported in REFUSED


#: A program that opens a namespace its library also has - ``namespace ROOT::Internal`` above
#: ROOT's ``RColumnElement`` - and then names one of the library's *other* classes inside it.
A_HEADER_IN_A_LIBRARY_NAMESPACE = r"""
namespace Lib { namespace Deep { struct Mine { int n; }; } }
void f()
{
   Lib::Deep::Mine m{1};
   Lib::Deep::Other::Key k{2, 3};
   (void)m; (void)k;
}
"""


def test_a_class_the_program_did_not_declare_keeps_the_namespaces_it_was_written_in() -> None:
    """The program's own namespaces are flattened - ``Lib::Deep::Mine`` is the class ``Mine``
    here - but a class the program never declared is the host's, asked for by the name the
    program wrote: flattening ``Lib::Deep::Other::Key`` into ``Other::Key`` would name
    something the host has not got, which is how ROOT's ``ROOT::Internal::RPagePool::RKey``
    came out as ``ROOT.RPagePool.RKey``."""
    python = translate(A_HEADER_IN_A_LIBRARY_NAMESPACE, "names.C")
    assert "m = Mine(1)" in python
    assert "CXX.Lib.Deep.Other.Key(2, 3)" in python


def test_a_member_s_const_template_argument_stays_in_the_layout() -> None:
    """A description of the class spells ``list<const T*>`` as it is declared, and what is
    computed over it tells that from ``list<T*>``."""
    python = translate(
        "class T {};\nclass Holder { public: std::list<const T*> held; std::list<T*> other; };\n",
        "holder.C",
    )
    assert "('held', 'std::list<const T*>', '', ()), ('other', 'std::list<T*>', '', ())" in python


def test_a_qualified_call_names_the_namespace_s_function_and_never_the_member() -> None:
    """``utility::Check(n)`` in a class that also declares a ``Check`` is the namespace's:
    C++ looks a qualified name up in the namespace it names, so the member is not a
    candidate. Reading it as the member passes the object where a number is due, which is
    ROOT's ``newstl`` holder calling ``utility::SetOrVerify`` and reaching its own five
    parameter ``SetOrVerify`` instead."""
    names = run_source(
        "namespace utility {\ntemplate <class T> int Check(T &value) { return value; }\n}\n"
        "class Holder {\npublic:\n   int Check(int entryNumber) { return -entryNumber; }\n"
        "   int Run() { int n = 7; return utility::Check(n); }\n};\n",
        "holder.C",
        call=False,
    )
    assert names["Holder"]().Run() == 7


def test_a_name_an_earlier_line_declared_in_a_namespace_is_found_there_unqualified() -> None:
    """A class member inside ``Lib::Deep`` naming a variable that only the host's namespace
    has is looked up in that namespace first - the declaration an earlier ``ProcessLine``
    kept in ``DECLARED["issue_15511"]["constructors"]``, never a flat host name."""
    lib = Dialect(name="lib", host_namespace="Lib")
    source = (
        "namespace Lib {\nnamespace Deep {\n"
        "struct Holder { int Get() { return value; } };\n}\n}\n"
        "int use() { Lib::Deep::Holder h; return h.Get(); }\n"
    )
    python = translate(source, "use.C", dialect=lib)
    assert "namespace_member(CXX, 'Lib.Deep', 'value')" in python
    host = SimpleNamespace(Lib=SimpleNamespace(Deep=SimpleNamespace(value=7)))
    assert run_source(source, "use.C", dialect=lib, namespace=host) == 7


def test_a_namespace_function_finds_the_namespaces_names_and_falls_back_to_the_host() -> None:
    """A free function inside a namespace looks in that namespace too, and a name the
    namespace does not have is still the host's own - ``gROOT`` or ``cout``."""
    lib = Dialect(name="lib", host_namespace="Lib")
    source = (
        "namespace Lib {\nnamespace Deep {\n"
        "int Get() { return value; }\n"
        "int Other() { return outside; }\n"
        "}\n}\n"
        "int use() { return Lib::Deep::Get() + Lib::Deep::Other(); }\n"
    )
    python = translate(source, "use.C", dialect=lib)
    assert python.count("namespace_member(CXX, 'Lib.Deep', 'value')") == 1
    assert python.count("namespace_member(CXX, 'Lib.Deep', 'outside')") == 1
    host = SimpleNamespace(Lib=SimpleNamespace(Deep=SimpleNamespace(value=7)), outside=3)
    assert run_source(source, "use.C", dialect=lib, namespace=host) == 10


def test_namespace_member_answers_the_namespaces_name_or_the_hosts_own() -> None:
    host = SimpleNamespace(outside=3, A=SimpleNamespace(B=SimpleNamespace(inside=7)))
    assert namespace_member(host, "A.B", "inside") == 7
    assert namespace_member(host, "A.B", "outside") == 3
    assert namespace_member(host, "Missing.Path", "outside") == 3
