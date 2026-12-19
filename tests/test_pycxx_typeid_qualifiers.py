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
