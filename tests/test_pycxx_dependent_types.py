"""A member named through what ``decltype`` works out, ``typename decltype(h)::Value_t``.

A framework's handle says what its values are through a member of its own type -
``RDataFrame``'s ``Histo1D`` names its ``Value_t`` - and a program names that member
through the variable it holds rather than through the class, since the class is one
``decltype`` alone can say. The member is kept by the name it spells; what it is is
a member of a type the translation works out only if the program declared it.
"""

from __future__ import annotations

import pytest

from pycxx import run_source


def test_a_member_of_what_decltype_names_is_the_type_a_local_alias_takes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = r"""
    #include <cstdio>
    struct Histo1D {
       using Value_t = double;
       Value_t total;
    };
    int dependent() {
       Histo1D h;
       h.total = 2.5;
       using value_t = typename decltype(h)::Value_t;
       value_t next = h.total + 1;
       printf("%g\n", next);
       return 0;
    }
    """
    run_source(source, "dependent.C")
    assert capsys.readouterr().out == "3.5\n"


def test_a_member_of_what_decltype_names_is_the_type_a_parameter_takes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = r"""
    #include <cstdio>
    struct Holder {
       using Value_t = int;
    };
    template <class H>
    int count_of(H &h) {
       using value_t = typename decltype(h)::Value_t;
       value_t n = 3;
       return n + 1;
    }
    int dependent_in_a_template() {
       Holder h;
       printf("%d\n", count_of(h));
       return 0;
    }
    """
    run_source(source, "dependent_in_a_template.C")
    assert capsys.readouterr().out == "4\n"


def test_a_member_of_a_type_named_outright_is_kept_as_that_member(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # ``typename Holder::Value_t`` names the class, which the translation knows, and reads
    # the same as the member through ``decltype``: the two spellings are one type.
    source = r"""
    #include <cstdio>
    struct Holder {
       using Value_t = int;
    };
    int named() {
       using value_t = typename Holder::Value_t;
       value_t n = 5;
       printf("%d\n", n);
       return 0;
    }
    """
    run_source(source, "named.C")
    assert capsys.readouterr().out == "5\n"
