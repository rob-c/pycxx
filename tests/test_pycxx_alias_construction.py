"""A local ``using`` alias builds the type it names, in calls and braced initialisers.

C++ gives a type alias two spellings of one type: ``Alias(x)`` is that type's constructor and
``Alias{x}`` a braced construction of it.  A body's alias ends with its block, so two functions
may give one name different types and a lambda inside one sees its enclosing function's.
"""

from __future__ import annotations

import pytest

from pycxx import run_source


def printed(source: str, capsys: pytest.CaptureFixture[str]) -> str:
    run_source(source, "aliases.C")
    return capsys.readouterr().out


def test_a_local_alias_of_a_named_class_builds_it_where_called(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``Alias(41)`` is ``Thing``'s constructor, not a call of a name the host does not have."""
    source = """
    struct Thing {
        int n;
        Thing(int x) : n(x) {}
    };

    void aliases() {
        using Alias = Thing;
        auto x = Alias(41);
        std::cout << x.n << std::endl;
    }
    """
    assert printed(source, capsys) == "41\n"


def test_a_braced_initialiser_through_an_alias_builds_the_type_it_names(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``A{1}`` with ``using A = std::vector<int>`` is the vector, not a name ``A``."""
    source = """
    #include <vector>

    void aliases() {
        using A = std::vector<int>;
        auto x = A{1};
        std::cout << x.size() << std::endl;
    }
    """
    assert printed(source, capsys) == "1\n"


def test_a_lambda_sees_the_alias_of_the_function_around_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two functions give ``Alias`` different classes; the lambda in the second builds its own."""
    source = """
    struct Thing {
        int n;
        Thing(int x) : n(x * 2) {}
    };
    struct Other {
        int n;
        Other(int x) : n(x) {}
    };

    void first() {
        using Alias = Thing;
        auto x = Alias(41);
        std::cout << x.n << std::endl;
    }

    void aliases() {
        using Alias = Other;
        auto h = [=]() { return Alias(42).n; };
        std::cout << h() << std::endl;
    }
    """
    assert printed(source, capsys) == "42\n"
