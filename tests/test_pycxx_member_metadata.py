"""A class's members carry the access, kind and storage a reflection dictionary reads.

ROOT's ``TDataMember::Property`` is answered from what the C++ declaration wrote, not only from
its type: whether a member is public, protected or private, a field, a static or pulled in by a
``using``-declaration, whether it lives in an anonymous union, and whether its pointer is const.
An unnamed struct or union member has no class of its own in the translation; its fields are the
enclosing class's storage, at the offsets the Itanium ABI gives them.
"""

from __future__ import annotations

import pytest

from pycxx import Refusal, run_source, translate

#: A class with a private anonymous struct and union, a private enumerator and const members.
ANONYMOUS = r"""
struct Outer {
private:
   struct { int inner; };
   union { int a; float b; };
   enum { kOne = 1 };
   const int ci = 3;
   static constexpr int sc = 4;
public:
   int pub;
};
"""

#: A base and a chain of using-declarations that reaches the base's own member.
USING = r"""
struct Base {
public:
   static int publicStatic;
   int publicVar;
protected:
   int protectedVar;
};
struct Derived : Base {
public:
   using Base::publicStatic;
protected:
   using Base::protectedVar;
};
struct Rederived : Derived {
public:
   using Derived::publicStatic;
};
"""


def test_cxx_member_meta_carries_access_kind_and_const_flags() -> None:
    source = r"""
    struct PT {
       int a[3];
       const int ci = 1;
       int *const cp = nullptr;
       const int *pc = nullptr;
       int &r = a[0];
       static constexpr int sc = 4;
       enum { kOne = 1 };
    private:
       int hidden;
    };
    """
    text = translate(source, "t.C")
    assert (
        "_cxx_member_meta_ = (('a', 'int', '', (3,), 'field', 'public', ()), "
        "('ci', 'const int', '', (), 'field', 'public', ('const',)), "
        "('cp', 'int*const', '', (), 'field', 'public', ()), "
        "('pc', 'const int*', '', (), 'field', 'public', ('const',)), "
        "('r', 'int&', '', (), 'field', 'public', ()), "
        "('hidden', 'int', '', (), 'field', 'private', ()), "
        "('sc', 'const int', '', (), 'static', 'public', ('const', 'constexpr')), "
        "('kOne', '', '', (), 'enum', 'public', ()))"
    ) in text


def test_an_unnamed_struct_and_union_are_laid_out_in_their_enclosing_class() -> None:
    text = translate(ANONYMOUS, "t.C")
    assert "_cxx_offsets_ = {'inner': 0, 'a': 4, 'b': 4, 'ci': 8, 'pub': 12}" in text
    assert "_cxx_size_ = 16" in text
    assert (
        "_cxx_member_meta_ = (('inner', 'int', '', (), 'field', 'private', ('anonymous',)), "
        "('a', 'int', '', (), 'field', 'private', ('union', 'anonymous')), "
        "('b', 'float', '', (), 'field', 'private', ('union', 'anonymous')), "
        "('ci', 'const int', '', (), 'field', 'private', ('const',)), "
        "('pub', 'int', '', (), 'field', 'public', ()), "
        "('sc', 'const int', '', (), 'static', 'private', ('const', 'constexpr')), "
        "('kOne', '', '', (), 'enum', 'private', ()))"
    ) in text


def test_a_using_declaration_through_another_using_declaration_finds_the_base_member() -> None:
    text = translate(USING, "t.C")
    lines = [line for line in text.splitlines() if "_cxx_member_meta_" in line]
    assert lines[-2:] == [
        "    _cxx_member_meta_ = (('publicStatic', 'int', '', (), 'using', 'public', "
        "('static',)), ('protectedVar', 'int', '', (), 'using', 'protected', ()))",
        "    _cxx_member_meta_ = (('publicStatic', 'int', '', (), 'using', 'public', "
        "('static',)),)",
    ]


def test_a_lambda_container_parameter_builds_rows_of_the_programs_class() -> None:
    source = r"""
    #include <vector>
    struct Item { int x; int y; };
    int t() {
       auto f = [](std::vector<Item> v) { return v[0].x + v[1].y; };
       return f({{1, 2}, {3, 4}});
    }
    """
    text = translate(source, "t.C")
    assert "[Item(*item) if isinstance(item, list) else item for item in v]" in text
    assert run_source(source, "t.C") == 5


def test_an_unnamed_struct_without_variables_at_file_scope_is_refused() -> None:
    with pytest.raises(Refusal, match="an unnamed struct, which has no name"):
        translate("struct { int a; };", "t.C")


def test_cxx_method_meta_carries_access_defaults_variadic_and_template_parameters() -> None:
    """A method's reflection record says what ``_cxx_methods_`` cannot: its access label, the
    ``= delete`` spelling, parameter names and defaults, template parameters and packs."""
    source = r"""
    struct A {
    protected:
       void prot(int x = 42);
    private:
       int priv() { return 1; }
    public:
       A(const char *s = "abc");
       A() = delete;
       template <class X = int, class... Ts> int tm(float f = 1.5, ...);
       using B::f;
    };
    template <class OUTER, class... Args> struct T { template <class X = OUTER> int Ya(); };
    """
    text = translate(source, "t.C")
    assert (
        "_cxx_method_meta_ = (('protected', None, ('x',), ('42',), (), False, False), "
        "('private', None, (), (), (), False, False), "
        "('public', None, ('s',), ('\"abc\"',), (), False, False), "
        "('public', 'delete', (), (), (), False, False), "
        "('public', None, ('f',), ('1.5',), (('X', 'int', False), ('Ts', None, True)), "
        "True, False))"
    ) in text
    assert "_cxx_uses_ = ((('B', 'f'), 'public'),)" in text
    assert "_cxx_template_ = (['OUTER', 'Args'], [None, None], [False, True])" in text


def test_cxx_bases_carries_each_bases_access() -> None:
    """``_cxx_bases_`` records the qualified base name and the access it is inherited with."""
    source = r"""
    namespace N { struct Base { int a; }; }
    struct Pub : public N::Base { int p; };
    struct Prot : protected N::Base { int q; };
    struct Priv : private N::Base { int r; };
    """
    text = translate(source, "t.C")
    assert "_cxx_bases_ = (('N::Base', 'public'),)" in text
    assert "_cxx_bases_ = (('N::Base', 'protected'),)" in text
    assert "_cxx_bases_ = (('N::Base', 'private'),)" in text
