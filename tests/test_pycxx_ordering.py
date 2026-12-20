"""The compiler chooses by C++ type while the Python values may all look the same."""

from __future__ import annotations

import pytest

from pycxx import Refusal, run_source, translate


def test_a_repeated_type_orders_partial_specialisations_and_function_templates() -> None:
    source = """
    template<class A, class B> struct Pair { int kind(){return 0;} };
    template<class A, class B> struct Pair<A*, B> { int kind(){return 1;} };
    template<class T> struct Pair<T*, T> { int kind(){return 2;} };
    template<class A, class B> int choose(A, B){return 3;}
    template<class T> int choose(T, T){return 4;}
    int prog(){
        Pair<int*, int> a;
        Pair<int*, double> b;
        return 1000*a.kind()+100*b.kind()+10*choose(1, 1)+choose(1, 1.);
    }
    """
    assert run_source(source, "prog.C") == 2143


def test_two_overloads_of_the_same_template_argument_keep_independent_bodies() -> None:
    source = """
    template<class T> int pick(T){return 1;}
    template<class T> int pick(T*){return 2;}
    struct X {
        template<class T> int tag(T){return 3;}
        template<class T> int tag(T*){return 4;}
    };
    int prog(){
        int n=3;
        X x;
        return 1000*pick(n)+100*pick(&n)+10*x.tag(n)+x.tag(&n);
    }
    """
    assert run_source(source, "prog.C") == 1234


def test_explicit_arguments_exclude_ordinary_overloads_and_convert_before_the_call() -> None:
    source = """
    int take(int){return 42;}
    template<class T> int take(T x){return sizeof(T);}
    template<class T> double times(T x){return 10.0*x;}
    int prog(){
        return take(1) + take<>(1) + take<double>(1) + times<int>(2.9);
    }
    """
    assert run_source(source, "prog.C") == 74


def test_a_template_template_parameter_and_its_argument_are_deduced_together() -> None:
    source = """
    template<class T> struct Box { T value; };
    template<template<class> class C, class T>
    int bytes(C<T> item){C<char> small; return sizeof(T) + sizeof(small);}
    int prog(){ Box<double> b; return bytes(b); }
    """
    assert run_source(source, "prog.C") == 9


def test_a_mutable_pointer_can_pass_to_a_const_template_parameter() -> None:
    source = """
    template<class T> int bytes(const T* item){return sizeof(T);}
    int prog(){int x = 1; return bytes(&x);}
    """
    assert run_source(source, "prog.C") == 4


def test_the_order_of_an_overload_set_cannot_choose_an_ambiguous_call() -> None:
    source = """
    template<class T, class U> int pick(T*, U){return 1;}
    template<class T, class U> int pick(T, U*){return 2;}
    int prog(){int x=2; return pick(&x, &x);}
    """
    with pytest.raises(Refusal, match="ambiguous call of the template pick"):
        translate(source, "prog.C")


def test_exact_types_and_promotions_are_decided_before_python_erases_widths() -> None:
    source = """
    int pick(long){return 1;}
    int pick(int){return 2;}
    int pick(double){return 3;}
    int pick(float){return 4;}
    int promote(long){return 5;}
    int promote(double){return 6;}
    int prog(){
        short s=7;
        return 10000*pick(1)+1000*pick(1L)+100*pick(1.f)+10*pick(s)+promote(2.f);
    }
    """
    assert run_source(source, "prog.C") == 21426


def test_neither_candidate_is_preferred_when_each_is_better_on_one_argument() -> None:
    source = """
    int pick(int, double){return 1;}
    int pick(double, int){return 2;}
    int prog(){return pick(1, 1);}
    """
    with pytest.raises(Refusal, match="ambiguous call of the function pick"):
        translate(source, "prog.C")


def test_a_specialisation_belongs_to_the_most_specialised_primary() -> None:
    source = """
    template<class T> int choose(T){return 1;}
    template<class T> int choose(T*){return 2;}
    template<> int choose<>(int*){return 3;}
    int prog(){int x = 1; return choose(x)*10+choose(&x);}
    """
    assert run_source(source, "prog.C") == 13


def test_pointer_qualification_is_kept_during_overload_resolution() -> None:
    source = """
    template<class T> int choose(T*){return 1;}
    template<class T> int choose(const T*){return 2;}
    int prog(){
        int x = 1;
        const int *p=&x;
        return choose(&x)*10+choose(p);
    }
    """
    assert run_source(source, "prog.C") == 12


def test_enumerators_depend_on_their_own_integer_template_argument() -> None:
    code = """
    template<class T, int N=4>
    struct Buffer { enum {count=N, end=count+1}; T data[N]; };
    int prog() {
        Buffer<int> a;
        Buffer<double, 3> b;
        return 100*a.count + 10*b.count + b.end;
    }
    """
    assert run_source(code, "prog.C") == 434


def test_external_constructors_of_same_named_class_templates_keep_their_namespace() -> None:
    code = """
    namespace left {
        template<class T> struct Box { int value; Box(); };
        template<class T> Box<T>::Box() : value(1) {}
    }
    namespace right {
        template<class T> struct Box { int value; Box(); };
        template<class T> Box<T>::Box() : value(2) {}
    }
    int prog() {
        left::Box<int> a;
        right::Box<int> b;
        return 10*a.value + b.value;
    }
    """
    assert run_source(code, "prog.C") == 12


def test_only_virtual_methods_dispatch_to_the_runtime_class_through_a_base_pointer() -> None:
    code = """
    struct Root { virtual int dynamic(){return 1;} };
    struct Base : Root { int dynamic(){return 2;} int fixed(){return 3;} };
    struct Derived : Base { int dynamic(){return 4;} int fixed(){return 5;} };
    int read(Base &r){return r.fixed();}
    int prog() {
        Derived d;
        Base *p = &d;
        return 100*p->fixed() + 10*p->dynamic() + read(d);
    }
    """
    assert run_source(code, "prog.C") == 343


def test_an_ordinary_function_beats_the_template_that_converts_just_as_it_does(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """C++ ranks each argument's conversion and, where a function and the template that
    would make the call need the same ones, takes the function - which is what
    ``increment(ev, value)`` of ``void increment(long, bool &)`` beside the template is.

    Neither argument is the parameter's own type, so the function is not the exact match
    ``_taking_exactly`` looks for, and the template deduces the cell's type exactly: the
    conversion the template needs for the first argument is the rank the tie-break weighs.
    """
    code = r"""
    #include <cstdio>
    template <typename T> bool rollover(long, T &) { return false; }
    bool rollover(long ev, float &value)
    {
       if (ev == 3) { value = 1.5f; return true; }
       return false;
    }
    template <typename T> void increment(long ev, T &value)
    {
       if (!rollover(ev, value))
          ++value;
    }
    void increment(long, bool &value) { value = !value; }
    int prog()
    {
       bool flag = true;
       increment(1, flag);
       float real = 0.0f;
       increment(3, real);
       printf("%d %.1f\n", (int)flag, real);
       return 0;
    }
    """
    run_source(code, "prog.C")
    assert capsys.readouterr().out == "0 1.5\n"
    python = translate(code, "prog.C")
    # A bool cell is the ordinary overload's, through the dispatcher the run chooses with.
    assert "increment__bool(" not in python
    # A float binds no ``bool &``, so the template is that call's, and its own call of
    # ``rollover`` reaches the ordinary float overload past the template beside it.
    assert "increment__float(3, real)" in python


def test_a_call_the_ordinary_function_takes_is_that_functions_own_and_not_the_dispatcher(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The rank that says which function is the call's also says how to write it: as that
    function's own name, ``increment__1``, not the run's ``increment``, which compares
    every candidate against the arguments an entry - 7.3 microseconds a call against 33
    nanoseconds, a fill loop's whole budget.
    """
    code = r"""
    #include <cstdio>
    template <typename T> void increment(long ev, T &value) { value = value + 2; }
    void increment(long, bool &value) { value = !value; }
    void increment(long, float &value) { value = 0.5f; }
    int prog()
    {
       bool flag = true;
       increment(1, flag);
       printf("%d\n", (int)flag);
       return 0;
    }
    """
    python = translate(code, "prog.C")
    assert "increment__1(1, flag)" in python
    run_source(code, "prog.C")
    assert capsys.readouterr().out == "0\n"
