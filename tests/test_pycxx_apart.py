"""Two namespaces of one program may each declare a name, and each use means its own.

What these programs print is what they print when a C++ compiler builds them.
"""

from __future__ import annotations

from pycxx import run_source, translate

PROGRAM = """
#include <iostream>
namespace A {
double f() { return 1; }
int g = 3;
enum E { kOne = 1 };
struct S {
  int v;
  S(int a) : v{a} {}
  ~S() {}
  int w();
};
int S::w() { return v + g; }
namespace In { int g = 30; int up() { return g + kOne; } }
double late();
template <class T> T id(T x) { return x; }
typedef int Num;
extern int elsewhere;
}
namespace B {
double f() { return 2; }
int g = 4;
enum E { kOne = 5 };
double h() { return f() + g + kOne; }
struct S { double v = 0.5; S(); double w() { return v * g; } };
double late();
template <class T> T id(T x) { return x + x; }
typedef double Num;
namespace In { int up() { return g; } }
}
"""


def printed(capsys, body: str, more: str = "") -> str:
    entry = f"void two() {{ {body} std::cout << std::endl; }}"
    run_source(f"{PROGRAM}{more}\n{entry}\n", "two.C")
    return capsys.readouterr().out.strip()


def test_functions_variables_and_enumerators_of_two_namespaces_are_each_their_own(capsys):
    body = "std::cout << A::f() << B::f() << A::g << B::g << A::kOne << B::kOne << A::E::kOne;"
    assert printed(capsys, body) == "1234151"


def test_a_name_inside_a_namespace_means_the_nearest_one_around_it(capsys):
    body = 'std::cout << B::h() << " " << A::In::up() << " " << B::In::up();'
    assert printed(capsys, body) == "11 31 4"


def test_classes_of_one_name_keep_their_own_constructors_and_members(capsys):
    more = "B::S::S() : v{0.5} { v += 1; }"
    body = 'A::S a(4); B::S b; std::cout << a.w() << " " << b.w();'
    assert printed(capsys, body, more) == "7 6"


def test_a_function_defined_outside_its_namespace_reads_that_namespaces_names(capsys):
    more = """
double A::late() { return f() * 10 + g; }
double B::late() { return f() * 10 + g; }
double of = A::f(), also = (B::f()) + 1;
"""
    assert printed(capsys, 'std::cout << A::late() << " " << B::late() << of << also;', more) == (
        "13 2413"
    )


def test_an_operator_and_a_destructor_defined_outside_read_their_namespaces_names(capsys):
    more = """
namespace A { struct P { int v; ~P(); int operator+(int more); }; }
A::P::~P() { std::cout << g; }
int A::P::operator+(int more) { return v + more + g; }
void added() { A::P p; p.v = 1; std::cout << (p + 10); }
"""
    assert printed(capsys, "added();", more) == "143"


def test_templates_and_typedefs_of_one_name_are_each_their_own(capsys):
    body = """
std::cout << A::id(3) << B::id(3) << " ";
A::Num n = 2; n += 1.5; B::Num m = 2; m += 1.5; std::cout << n << " " << m;"""
    assert printed(capsys, body) == "36 3 3.5"


def test_a_variable_written_through_a_pointer_is_its_own_namespaces(capsys):
    body = "int *p = &A::g; *p = 33; B::g += 2; std::cout << A::g << B::g;"
    assert printed(capsys, body) == "336"


def test_what_a_using_brings_in_is_read_until_its_block_ends(capsys):
    more = """
double directive() { using namespace A; return f() + g; }
double declaration() { using B::g; return g; }
double nothing() { using Other = int; using namespace std; Other f = 7; return f; }
double block() { { using A::f; if (f() != 1) return -1; } int f = 7; return f; }
"""
    body = "std::cout << directive() << declaration() << nothing() << block();"
    assert printed(capsys, body, more) == "4477"


def test_the_global_one_is_found_by_its_bare_name_and_by_the_global_scopes(capsys):
    more = "double f() { return 9; } double g2() { return f() + ::f() + A::f(); }"
    assert printed(capsys, "std::cout << g2();", more) == "19"


def test_a_name_that_is_also_a_classs_member_is_left_as_it_was_written():
    python = translate(
        "namespace A { int n = 1; struct In { int n; enum { kA }; enum Named { kB };"
        " struct Deep {}; typedef int T; void go(); In(); }; }\n"
        "namespace B { int n = 2; }\nint main() { A::In i; return i.n; }\n",
        "members.cxx",
    )
    assert "__kept_in__" not in python


def test_names_in_the_standards_namespace_are_never_changed():
    python = translate(
        "namespace std { int mine() { return 1; } }\nnamespace A { int mine() { return 2; } }\n"
        'extern "C" { int other() { return 3; } }\nnamespace { int hidden = 4; }\n'
        "int main() { return A::mine() + std::mine(); }\n",
        "standard.cxx",
    )
    assert "def mine__kept_in__A():" in python
    assert "def mine():" in python


def test_a_layout_and_a_message_spell_a_name_as_the_program_does():
    python = translate(
        "namespace A { struct S { int a; }; enum { kX }; enum class C { kY }; }\n"
        "namespace B { struct S { double b; } made; enum { kX }; enum class C { kY }; }\n"
        "template <class T> struct Box { T x; void f(); };\n"
        "template <class T> void Box<T>::f() {}\n"
        "int main() { A::S *s = new A::S(); s->a = 1; return s->a; }\n",
        "layouts.cxx",
    )
    assert "('A::S', (), (('a', 'int', '', ()),))" in python
    assert "('B::S', (), (('b', 'double', '', ()),))" in python
    assert "class S__kept_in__A:" in python
