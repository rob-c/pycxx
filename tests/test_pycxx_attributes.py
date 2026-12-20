"""An attribute written after a declarator, ``SourceT val [[maybe_unused]]``.

C++ 11 lets the attribute-specifier-sequence come after the declarator as well as before
the declaration, and ROOT's headers use it for the parameters of function templates it
wants no warning from - ``tree/ntuple/src/RColumnElement.hxx``:

    template <typename DestT, typename SourceT>
    inline void EnsureValidRange(SourceT val [[maybe_unused]])

Nothing a translation does comes of an attribute, so what matters is that the declaration
still parses: the ``[[`` is no subscript (which ``dimensions`` would have taken it for and
refused), and the parameter, the variable and the member are the ones they name.
"""

from __future__ import annotations

import pytest

from pycxx import run_source, translate


def test_a_parameters_trailing_attribute_is_no_part_of_its_declaration(
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = r"""
    #include <cstdio>
    template <typename DestT, typename SourceT>
    inline void EnsureValidRange(SourceT val [[maybe_unused]])
    {
       printf("%d\n", (int)val);
    }
    void prog() { EnsureValidRange<int>(7); }
    """
    run_source(source, "prog.C")
    assert capsys.readouterr().out == "7\n"
    assert "def EnsureValidRange__int_int(val)" in translate(source, "prog.C")


def test_a_variable_and_a_member_keep_the_attributes_written_after_them(
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = r"""
    #include <cstdio>
    struct Point { int x [[maybe_unused]]; double y [[maybe_unused]] = 2.5; };
    static int keep [[maybe_unused]] = 5;
    int f(int a [[maybe_unused]], int b, double c [[maybe_unused]] = 1.5)
    {
       int local [[maybe_unused]] = 9;
       return a + b + (int)c + local;
    }
    int prog()
    {
       Point p;
       p.x = 3;
       printf("%d %d %.1f %d\n", keep, p.x, p.y, f(1, 2));
       return 0;
    }
    """
    run_source(source, "prog.C")
    assert capsys.readouterr().out == "5 3 2.5 13\n"


def test_an_array_after_a_declarator_is_still_a_subscript_and_not_an_attribute(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``int a[3]`` and ``int a [[maybe_unused]]`` both begin with a bracket: the second
    bracket is what tells them apart, and the array's size is still read as one."""
    source = r"""
    #include <cstdio>
    int prog()
    {
       int a[3] [[maybe_unused]] = {1, 2, 3};
       printf("%d %d\n", a[0], a[2]);
       return 0;
    }
    """
    run_source(source, "prog.C")
    assert capsys.readouterr().out == "1 3\n"
