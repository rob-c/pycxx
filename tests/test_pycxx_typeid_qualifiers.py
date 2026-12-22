"""``typeid(T)``'s spelling keeps every qualifier the type was written with.

ROOT's RNTuple normalises a field's type name from the type ``typeid`` of a C++ type names,
and an instantiation's name is part of what it normalises: ``InnerCV<const volatile int>``
is a different name from ``InnerCV<const int>``, so the ``volatile`` a macro writes has to
reach the string - the one the layout is named by, and the one ``typeid`` is asked about.
"""

from __future__ import annotations

from pycxx import translation


def test_the_name_of_a_typeid_keeps_the_volatile_a_template_argument_was_written_with() -> None:
    """``typeid(InnerCV<const volatile int>)`` names ``const volatile int`` in its argument,
    which is what a file's normaliser is handed; a dropped ``volatile`` makes the name one
    of a different C++ type, and ROOT's own answer keeps it."""
    made = translation(
        """
        template <class A, class B> struct InnerCV {};
        void p() { typeid(InnerCV<const int, const volatile int>); }
        """
    ).python
    assert "typeid_of('InnerCV<const int, const volatile int>')" in made


def test_an_instantiation_is_named_with_the_qualifiers_its_arguments_carry() -> None:
    """The class a macro's template makes is named for its arguments as C++ spells them, so
    ``InnerCV<const volatile int>`` and ``InnerCV<const int>`` are two classes, and the name
    C++ gives each is the one its layout carries."""
    made = translation(
        """
        template <class A> struct InnerCV { A held; };
        void p() {
          InnerCV<const volatile int> one;
          InnerCV<const int> two;
          (void)one; (void)two;
        }
        """
    ).python
    assert "('InnerCV<const volatile int>', (), (('held', 'int', '', ()),))" in made
    assert "('InnerCV<const int>', (), (('held', 'int', '', ()),))" in made


def test_a_typeid_of_a_template_parameter_is_answered_in_each_instance() -> None:
    """``typeid(T).name()`` inside a class template: each instance is translated with its
    argument in, so the instance asks about ``int`` - and the template's own body, which no
    instance runs, names the parameter it cannot resolve rather than refusing the template,
    which would leave every instance untranslated. ``SimpleCollectionProxy`` in ROOT's ntuple
    tests writes exactly this in its constructor."""
    made = translation(
        """
        template <class T> struct Proxy {
          Proxy() : named(typeid(T).name()) {}
          const char *named;
        };
        void p() { Proxy<int> one; (void)one; }
        """
    ).python
    assert "typeid_of('int')" in made
    assert "class Proxy__int" in made
    assert "class Proxy:" in made


def test_the_template_body_names_the_parameter_and_refuses_only_when_it_is_reached() -> None:
    """The template's own body is written once, for a use whose arguments nothing worked out.
    Asking the type of a parameter there is a runtime refusal in a full sentence that names
    the parameter, so a program that never uses the template uninstantiated is never refused
    for it - which is what keeps ``SimpleCollectionProxy`` translatable at all."""
    import pytest

    from pycxx.errors import Refusal
    from pycxx.runtime.objects import typeid_unresolved

    made = translation(
        """
        template <class T> struct Proxy {
          const char *name() const { return typeid(T).name(); }
        };
        """
    ).python
    assert "typeid_unresolved('T')" in made
    with pytest.raises(Refusal, match="template parameter T"):
        typeid_unresolved("T")
