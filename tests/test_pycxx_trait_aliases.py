"""The aliases ``<type_traits>`` gives a type, and ``std::ratio``, as a translation answers them.

``using T = std::remove_const_t<const int>;`` makes ``T`` another spelling of ``int``, so
a trait asked of ``T`` must answer as it would of ``int``: the translator compares the
types a trait is asked of by what they are, and a type an alias stands for is the type it
stands for - where the spelling was compared instead, ``std::is_same_v<T, int>`` called
one type two. Either spelling of an alias works the same, ``std::decay_t<U>`` and
``typename std::decay<U>::type``, as both are C++'s own.

The standard's types answer for their constant members too: ``std::integral_constant<int,
2>::value`` is the ``2`` a template chooses a branch on, and ``std::ratio<2, 4>`` the
fraction one half, its ``num`` and ``den`` the reduced terms C++ keeps - and a
``std::ratio<N, D>`` a duration is given is the tick it counts in, as ``std::milli`` is.
"""

from __future__ import annotations

from pycxx import run_source


def test_a_remove_const_alias_names_the_plain_type(capsys) -> None:
    """``std::remove_const_t<const int>`` is ``int``, by either of its spellings and
    wherever a trait is asked of it - the alias, the direct argument, and the nested
    ``typename std::remove_const<const int>::type`` were three types that were one."""
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() {
      using T = std::remove_const_t<const int>;
      printf("%d\n", std::is_same_v<T, int>);
      printf("%d\n", std::is_same_v<std::remove_const_t<const int>, int>);
      printf("%d\n", std::is_same_v<typename std::remove_const<const int>::type, int>);
      printf("%d\n", std::is_integral_v<std::remove_const_t<const int>>);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n1\n1\n1\n"


def test_reference_decay_and_conditional_aliases_name_their_types(capsys) -> None:
    """``remove_reference_t<int&>`` is ``int``, ``decay_t<const int&>`` is ``int`` with
    neither the reference nor the ``const`` a by-value copy keeps, and ``conditional_t``
    is whichever of its two types the constant condition chooses."""
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() {
      using R = std::remove_reference_t<int&>;
      using D = std::decay_t<const int&>;
      using C = std::conditional_t<true, int, double>;
      using N = std::conditional_t<false, int, double>;
      printf("%d\n", std::is_same_v<R, int>);
      printf("%d\n", std::is_same_v<D, int>);
      printf("%d\n", std::is_same_v<C, int>);
      printf("%d\n", std::is_same_v<N, double>);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n1\n1\n1\n"


def test_a_common_type_alias_names_the_type_arithmetic_makes(capsys) -> None:
    """``common_type_t<int, double>`` is ``double``, the type C++'s arithmetic conversions
    make of values of both - and of two of one type, that type."""
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() {
      using W = std::common_type_t<int, double>;
      using S = std::common_type_t<int, int>;
      printf("%d\n", std::is_same_v<W, double>);
      printf("%d\n", std::is_same_v<S, int>);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n1\n"


def test_a_make_unsigned_or_make_signed_alias_keeps_the_type_s_width(capsys) -> None:
    """``make_unsigned_t<short>`` is ``unsigned short`` and ``make_signed_t<unsigned long>``
    is ``long``: the type of the same width and the other signedness, so ``sizeof`` of an
    alias is the width of the type it was made from.

    ROOT's ``RColumnElement.hxx`` writes ``sizeof(std::make_unsigned_t<DestT>)`` inside a
    class template of its own - the width of the narrowing a packed column converts to -
    and no alias was known here, so the whole of that header refused.
    """
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() {
      using U = std::make_unsigned_t<short>;
      using S = std::make_signed_t<unsigned long>;
      printf("%d\n", std::is_same_v<U, unsigned short>);
      printf("%d\n", std::is_same_v<S, long>);
      printf("%lu %lu\n", (unsigned long)sizeof(U), (unsigned long)sizeof(S));
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1\n1\n2 8\n"


def test_integral_constant_value_is_the_constant_it_stands_for(capsys) -> None:
    """``std::integral_constant<int, 2>::value`` is the ``2`` - a static member the
    type carries, which a template's condition reads; the runtime once reached for it
    as ``integral_constant.value['int', 2]`` and subscripted a number."""
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() { printf("%d\n", std::integral_constant<int, 2>::value); }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "2\n"


def test_ratio_num_and_den_are_the_fraction_in_its_lowest_terms(capsys) -> None:
    """``std::ratio<2, 4>`` is the fraction one half: ``num`` and ``den`` are the
    reduced terms, as C++ normalises them - and a ``D`` of one may be left unwritten."""
    source = r"""
    #include <ratio>
    #include <cstdio>
    void p() {
      printf("%lld %lld\n", (long long)std::ratio<2, 4>::num, (long long)std::ratio<2, 4>::den);
      printf("%lld %lld\n", (long long)std::ratio<60>::num, (long long)std::ratio<60>::den);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 2\n60 1\n"


def test_a_duration_counts_in_the_tick_a_ratio_spells(capsys) -> None:
    """``std::chrono::duration<int, std::ratio<1, 1000>>`` counts milliseconds, and a
    sum of two such durations keeps the finer of the two ticks - where a ``ratio<N, D>``
    the runtime did not read fell back to whole seconds and lost the difference."""
    source = r"""
    #include <chrono>
    #include <ratio>
    #include <cstdio>
    void p() {
      std::chrono::duration<int, std::ratio<1, 1000>> d(5);
      auto e = d + std::chrono::duration<int, std::ratio<1, 1000000>>(2000);
      printf("%lld %lld\n", (long long)d.count(), (long long)e.count());
      auto k = std::chrono::duration<int, std::kilo>(4) + std::chrono::seconds(1);
      printf("%lld\n", (long long)k.count());
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "5 7000\n4001\n"


def test_a_conditional_whose_condition_is_a_trait_answers_by_it(capsys) -> None:
    """The condition of a ``conditional`` is a constant C++ works out, and three spellings of
    one are read: ``std::is_same<A, B>::value``, which inside a template argument list the
    parser reads as the type-id it looks like, ``is_same_v<A, B>``, and a ``sizeof``
    comparison. Each variable is of the type its condition chose - an ``int`` stores
    ``1.5`` as ``1``, a ``double`` keeps it - so the numbers printed are the proof.
    """
    source = r"""
    #include <type_traits>
    #include <cstdio>
    void p() {
      typename std::conditional<std::is_same<int, int>::value, int, double>::type a = 1.5;
      std::conditional_t<std::is_same_v<int, char>, int, double> b = 2.5;
      typename std::conditional<sizeof(int) == 4, int, char>::type c = 3.5;
      printf("%g %g %g\n", a, b, c);
    }
    """
    run_source(source, "p.C")
    assert capsys.readouterr().out == "1 2.5 3\n"


#: An enum's own type, named through the standard's alias - ``std::underlying_type_t<E>`` is
#: the integer type written after the enum's ``:``, and C++'s ``int`` where none is.
UNDERLYING = r"""
#include <type_traits>
#include <limits>
#include <cstdio>

enum class Narrow : signed char { one };
enum class Wide : unsigned int { one };
enum Plain { one };

void p() {
   using A = std::underlying_type_t<Narrow>;
   using B = std::underlying_type_t<Wide>;
   using C = std::underlying_type_t<Plain>;
   printf("%d %d\n", std::is_signed_v<A>, std::is_signed_v<B>);
   printf("%lu %lu %lu\n", sizeof(A), sizeof(B), sizeof(C));
   printf("%d %u %d\n", (int)std::numeric_limits<A>::max(), (unsigned)std::numeric_limits<B>::max(),
          (int)std::numeric_limits<C>::min());
}
"""


def test_the_underlying_type_of_an_enum_is_the_type_its_declaration_gives(capsys) -> None:
    """``underlying_type_t<E>`` is what an enum is held in, so its range is that type's:
    ``signed char`` for ``enum class Narrow : signed char``, ``unsigned int`` for a ``Wide``
    declaring one, and ``int`` for an enum that writes none - which is the range a root test
    fills an enum field to and from (``gtest/tree/ntuple/ntuple_types.cxx``). The signedness
    a trait answers of the alias is the underlying type's too, and so is the size
    ``sizeof`` gives it."""
    run_source(UNDERLYING, "p.C")
    assert capsys.readouterr().out == "1 0\n1 4 4\n127 4294967295 -2147483648\n"
