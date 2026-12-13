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

from pycxx import run_source, translate
from pycxx.runtime.namespace import DECLARED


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
