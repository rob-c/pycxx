"""A translated object's lifetime: its destructor, its class's statics, and cppyy's heuristic.

roottest/python/memory/memory is what these pin: an object counts itself in and out through a
class static, ``del`` runs the destructor, ``obj.counter = 1`` writes the static C++ would write,
and a call the heuristic policy takes as handing the object to C++ leaves the destructor to the
explicit ``TClass::Destructor``.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate
from pycxx.runtime import objects

#: The counted class of roottest/python/memory/MemTester.C, less the copy constructor.
COUNTED = r"""
class Counted {
public:
   static int live;
   Counted() { ++live; }
   ~Counted() { --live; }
   void Nothing() {}
   static void Take(Counted *) {}
   static void Look(const Counted &) {}
};

int Counted::live = 0;
"""


def _counted(source: str = COUNTED):
    """The translated class, and the module it lives in - its statics last as long as they do."""
    module = run_source(source, "counted.cxx", call=False)
    return module["Counted"]


def test_a_collected_object_runs_its_destructor():
    """``del a`` is the end of the instance's Python life, and so of its C++ one."""
    counted = _counted()
    assert counted.live == 0
    a = counted()
    b = counted()
    assert counted.live == 2
    del a
    assert counted.live == 1
    del b
    assert counted.live == 0


def test_an_instance_writing_a_static_writes_the_class():
    """C++'s ``obj.counter = 1`` is the static's, not a field the instance gains."""
    counted = _counted()
    a = counted()
    a.live = 5
    assert counted.live == 5
    assert "live" not in vars(a)


def test_an_instance_writing_a_field_keeps_it_to_itself():
    counted = _counted()
    a = counted()
    a.note = "mine"
    assert a.note == "mine"
    assert "note" not in vars(counted)
    assert not hasattr(counted, "note")


def test_a_subclass_writing_a_static_writes_the_class_that_declares_it():
    """A Python subclass of a translated class inherits ``__setattr__``; C++ still writes the
    static of the class that declared it, so ``D().live = 7`` is ``Counted::live``, not ``D``'s."""
    counted = _counted()

    class Derived(counted):
        def __init__(self):
            super().__init__()

    d = Derived()
    d.live = 7
    assert counted.live == 7
    assert "live" not in vars(Derived)


def test_a_class_without_statics_has_no_static_write_to_redirect():
    python = translate("class Plain { public: int f; };\n", "plain.cxx")
    assert "_cxx_statics_" not in python
    assert "__setattr__" not in python


def test_a_static_nothing_may_write_needs_no_write_redirected():
    """A constant is the class's for good; a pointer to one is a variable like any other."""
    python = translate("struct K { static const int k = 2; constexpr static double q = 0.5; };")
    assert "k = 2" in python and "__setattr__" not in python
    python = translate("struct P { static const char *name; static const int k = 2; };")
    assert "_cxx_statics_ = ['name']" in python and "__setattr__" in python


def test_a_class_without_a_destructor_gets_no_finalizer():
    """Nothing is emitted to run at collection, so an instance is collected as any Python one."""
    python = translate("class Plain { public: int f; };\n", "plain.cxx")
    assert "__del__" not in python


def test_a_destructor_runs_once_however_many_paths_reach_it():
    """``delete p``, a scope's end and ``del`` may all arrive; the first one is the destructor."""
    counted = _counted()
    a = counted()
    a._destruct()
    a._destruct()
    assert counted.live == 0
    del a
    assert counted.live == 0


def test_a_released_object_survives_del_until_it_is_destroyed_explicitly(monkeypatch):
    """With the heuristic policy on, a non-const pointer call is taken as C++ keeping the
    object: ``del`` leaves it, and ``TClass::Destructor`` is what destroys it - once."""
    monkeypatch.setattr(objects, "HEURISTIC", True)
    counted = _counted()
    kept = counted()
    counted.Take(kept)
    assert counted.live == 1
    del kept
    assert counted.live == 1

    gone = counted()
    counted.Take(gone)
    gone._destruct()
    assert counted.live == 1
    del gone
    assert counted.live == 1


def test_a_const_reference_call_gives_up_nothing(monkeypatch):
    """A const reference cannot take ownership, so the heuristic says nothing about it."""
    monkeypatch.setattr(objects, "HEURISTIC", True)
    counted = _counted()
    a = counted()
    counted.Look(a)
    assert not a._cxx_released
    del a
    assert counted.live == 0


def test_a_call_releases_nothing_while_the_heuristic_is_off():
    """ROOT 6.40's default: the caller owns what it passes, so ``del`` destroys it."""
    counted = _counted()
    a = counted()
    counted.Take(a)
    assert not a._cxx_released
    del a
    assert counted.live == 0


def test_a_released_value_that_cannot_be_marked_is_left_alone(monkeypatch):
    """A call may be handed something with no ``__dict__`` - a number, a plain object - and
    the heuristic has nowhere to put its flag; that is not an error, just nothing to say."""
    monkeypatch.setattr(objects, "HEURISTIC", True)
    objects.release(3)
    objects.release(object())


def test_the_heuristic_switch_answers_with_the_policy_it_replaced(monkeypatch):
    """``ROOT.SetHeuristicMemoryPolicy`` asks this for the value in force before the call."""
    monkeypatch.setattr(objects, "HEURISTIC", False)
    assert (objects.set_heuristic(True), objects.HEURISTIC) == (False, True)
    assert (objects.set_heuristic(1), objects.HEURISTIC) == (True, True)
    assert (objects.set_heuristic(0), objects.HEURISTIC) == (True, False)


@pytest.mark.parametrize("python", ["release", "set_heuristic", "HEURISTIC"])
def test_the_heuristic_is_the_translators_to_keep(python: str):
    """What a translated destructor's lifetime depends on is spelled in the runtime's own file."""
    assert hasattr(objects, python)


def test_a_smart_pointer_that_holds_nothing_destroys_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``std::unique_ptr<TFile> f{TFile::Open(...)}`` of a file that is not there."""
    run_source(
        """
        struct Held { ~Held() { printf("gone\\n"); } };
        Held *made(bool there) { return there ? new Held() : nullptr; }
        void f(bool there) {
           std::unique_ptr<Held> held{made(there)};
           if (!held) { printf("nothing\\n"); return; }
           printf("held\\n");
        }
        void held() { f(true); f(false); }
        """,
        "held.C",
    )
    assert capsys.readouterr().out == "held\ngone\nnothing\n"


def test_static_objects_are_destroyed_once_in_reverse_order_before_streams_close(monkeypatch):
    seen = []

    class Item:
        _cxx_released = False

        def _destruct(self):
            seen.append(self)

    first, last, released = Item(), Item(), Item()
    released._cxx_released = True
    monkeypatch.setattr(objects, "STATIC", [{"first": first, "last": last, "alias": first,
                                           "released": released}])
    monkeypatch.setattr("pycxx.runtime.namespace.DECLARED", {"Item": Item})
    objects.exiting()
    assert seen == [last, first]


HAND_CALLED = r"""
#include <cstdio>

class Counted {
public:
   static int live;
   Counted() { ++live; }
   ~Counted() { --live; }
};

int Counted::live = 0;

void by_hand() {
   Counted *one = new Counted();
   Counted two;
   printf("%d\n", Counted::live);
   one->~Counted();
   printf("%d\n", Counted::live);
   two = Counted();
}
"""


def test_a_destructor_called_by_hand_runs_it_once(capsys) -> None:
    """``one->~Counted()`` runs the destructor the class declares, as C++ writes it: the
    counted class is one object lighter afterwards, and the object's own scope still ends
    the other."""
    run_source(HAND_CALLED, "by_hand.C")
    assert capsys.readouterr().out == "2\n1\n"


def test_a_library_class_s_destructor_called_by_hand_is_the_runtime_s_delete() -> None:
    """A class the program does not declare has the library's destructor, which the runtime's
    ``delete`` is the one written-down way of running - a program's own object of the name is
    no cell to reach into, and refusing the call outright leaves the statement unwritten."""
    python = translate(
        """
        #include <memory>
        void f()
        {
           auto held = std::make_unique<Thing>();
           auto raw = new Thing();
           raw->~Thing();
           held->~Thing();
        }
        """,
        "hand.cxx",
    )
    assert "(lambda: delete(raw))()" in python
    assert "(lambda: delete(held))()" in python


#: A class template's destructor called by hand, written with the template's name and with
#: its arguments - the two spellings C++ allows of the one destructor of ``Held<int>``.
TEMPLATE_DESTRUCTOR = r"""
#include <cstdio>
#include <memory>

template <typename T>
struct Held {
   static int live;
   Held() { ++live; }
   ~Held() { --live; }
};

template <typename T> int Held<T>::live = 0;

void held()
{
   auto one = std::make_unique<Held<int>>();
   printf("%d\n", Held<int>::live);
   one->~Held<int>();
   printf("%d\n", Held<int>::live);
   auto two = std::make_unique<Held<double>>();
   two->~Held();
   printf("%d\n", Held<int>::live);
}
"""


def test_an_instances_destructor_by_hand_is_the_one_its_template_declares(capsys) -> None:
    """``one->~Held<int>()`` and ``two->~Held()`` name the destructor of an instance of a
    class template, which the translation keeps as a class of its own - ``Held__int``: the
    name the member is written with is the template's, so both are recognised as the object's
    own destructor and each instance loses one live object. clang 17 prints ``1 0 0`` of the
    same C++, the third count of the *other* instance's static staying where it was."""
    run_source(TEMPLATE_DESTRUCTOR, "held.cxx")
    assert capsys.readouterr().out == "1\n0\n0\n"


#: The same destructor reached through a pointer to the instance, ``Held<int> *p``, whose
#: class here is the instance's own - ``Held__int`` - while the destructor C++ writes is the
#: template's, ``~Held()``. clang 17 prints ``1 0 0`` of the same C++, one live object each
#: time a fresh one is made and none after the destructor ran.
INSTANCE_BY_HAND = r"""
#include <cstdio>

template <typename T>
struct Held {
   static int live;
   Held() { ++live; }
   ~Held() { --live; }
};

template <typename T> int Held<T>::live = 0;

template <typename T> Held<T> *fresh() { return new Held<T>(); }

void instance_by_hand()
{
   Held<int> *one = fresh<int>();
   printf("%d\n", Held<int>::live);
   one->~Held();
   printf("%d\n", Held<int>::live);
   Held<int> *two = fresh<int>();
   two->~Held<int>();
   printf("%d\n", Held<int>::live);
}
"""


def test_an_instance_reached_through_a_pointer_ends_by_its_own_destructor(capsys) -> None:
    """``one->~Held()`` where ``one`` is a ``Held<int> *``: the class is the instance's, the
    destructor's name the template's, and the destructor the translation keeps on the
    instance is written ``~Held__int`` - so the body is found by what it is, a member of the
    class whose name begins with ``~``, and the live count falls as C++'s does."""
    run_source(INSTANCE_BY_HAND, "instance_by_hand.cxx")
    assert capsys.readouterr().out == "1\n0\n0\n"


def test_a_standins_static_of_a_parameters_size_refuses_only_when_it_is_read() -> None:
    """A stand-in class body runs its members' initialisers when the class is made, so a
    ``static constexpr std::size_t kBytes = sizeof(T)`` of the stand-in must not carry the
    refusing call as its value - the module would refuse at import, before any instance
    is made. The descriptor holds the refusal to the first read of the stand-in's own
    member, and every instance gives the member its real value."""

    program = """
    #include <cstddef>
    template <typename T>
    class Sized {
    public:
        static constexpr std::size_t kBytes = sizeof(T);
    };
    Sized<char> small;
    """
    namespace = run_source(program, "standin_static.cpp", call=False)
    assert namespace["Sized__char"].kBytes == 1
    from pycxx.errors import Refusal

    with pytest.raises(Refusal, match="stand-in cannot name"):
        _ = namespace["Sized"].kBytes


def test_a_declaration_whose_type_is_unknown_copies_what_it_takes():
    """``auto t2{t1}`` makes a second object even of a type this translation cannot name.

    C++'s declaration runs a copy constructor; sharing the name instead makes one object
    with two names, which is what a class counting its pins sees. A ROOT reader's active
    entry token is such a type - a class the macro never declared - and ``t1.Reset()`` of
    one name must drop one pin, not the only one.
    """
    python = translate("void f() { auto t1 = labFactory(); auto t2{t1}; }", "f.cxx")
    assert "t1 = CXX.labFactory()" in python
    assert "t2 = value_copy(t1)" in python


def test_a_cell_answers_the_two_members_a_smart_pointer_to_a_number_has() -> None:
    """A ``std::unique_ptr<int>`` taken out of a call whose type nothing names is a cell, so
    ``p.reset(q)`` and ``p.release()`` are asked of the cell: what a pointer to a number holds
    owns nothing to end, and re-pointing it holds the number given, which the read after it
    must see.

    ROOT's ``gtest/core/foundation/testException`` re-points a ``unique_ptr<int>`` unwrapped
    from an ``RResult`` exactly so, and the holder there has no type the translation can name -
    ``auto number = labPointer(); number.reset(2);`` is written as the call it is. A type the
    program does have is the smart pointer's own statement, unchanged."""
    from pycxx.std.cells import Cell

    python = translate("void f() { auto number = labPointer(); number.reset(2); }", "f.cxx")
    assert "number.reset(2)" in python
    typed = translate(
        "#include <memory>\nvoid f() { auto p = std::make_unique<int>(1); p.reset(); }", "f.cxx"
    )
    assert "p = reset_pointer(p)" in typed

    number = Cell(1, "int")
    number.reset()
    assert number.value == 0
    number.reset(2)
    assert number.value == 2
    assert number.release() == 2
    assert number.value == 0


def test_a_vector_destroys_its_elements_as_the_scope_ends(capsys) -> None:
    """A ``std::vector`` of a class with a destructor runs each element's destructor when its
    block ends, before the statement after the block."""
    run_source(
        r"""
        #include <cstdio>
        #include <vector>
        struct B { ~B() { printf("gone\n"); } };
        void d() {
          {
            std::vector<B> v;
            v.emplace_back(B{});
            printf("in\n");
          }
          printf("after\n");
        }
        """,
        "d.C",
    )
    assert capsys.readouterr().out == "gone\nin\ngone\nafter\n"


def test_dereferencing_a_new_array_copies_its_first_element(capsys) -> None:
    """``*p`` of a ``new C[2]`` pointer is the first element, which ``push_back`` copies."""
    run_source(
        r"""
        #include <cstdio>
        #include <vector>
        struct C {
          int v;
          static int copies;
          C(int x = 0) : v(x) {}
          C(const C &o) : v(o.v) { ++copies; }
        };
        int C::copies = 0;
        void p() {
          C *p = new C[2];
          std::vector<C> v;
          v.push_back(*p);
          printf("%d %d %d\n", (int)v.size(), v[0].v, C::copies);
        }
        """,
        "p.C",
    )
    assert capsys.readouterr().out == "1 0 1\n"


def test_a_using_constructor_forwards_arguments_and_initialises_fields():
    """``using Base::Base`` gives the derived class an ``__init__`` that calls its base."""
    source = r"""
    struct Base { int x; Base(int v) { x = v; } };
    struct Derived : Base { using Base::Base; int y = 5; };
    """
    module = run_source(source, "using.cxx", call=False)
    made = module["Derived"](7)
    assert (made.x, made.y) == (7, 5)
    python = translate(source, "using.cxx")
    assert "_cxx_bases_ = (('Base', 'public'),)" in python
    assert "Base.__init__(self, v)" in python


def test_a_destructor_destroys_members_and_bases_after_its_body():
    """``_destruct`` runs the class's own destructor body, then its fields and bases once."""
    source = r"""
    struct Part { static int gone; ~Part() { ++gone; } };
    int Part::gone = 0;
    struct Base { static int gone; ~Base() { ++gone; } };
    int Base::gone = 0;
    struct Derived : Base { Part part; int plain; ~Derived() {} };
    """
    module = run_source(source, "destroy.cxx", call=False)
    made = module["Derived"]()
    assert (module["Part"].gone, module["Base"].gone) == (0, 0)
    made._destruct()
    assert (module["Part"].gone, module["Base"].gone) == (1, 1)
    made._destruct()
    assert (module["Part"].gone, module["Base"].gone) == (1, 1)
