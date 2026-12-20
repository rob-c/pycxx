"""What a function answers with, when C++ leaves its return type to the body.

ROOT's dataframe asks a ``Define`` the C++ type of the function it is given, and writes
a column of that type; a lambda written without ``-> T`` has the type its ``return``
statements deduce, so a translation that keeps only the Python must say it somewhere.
``f.__cxx_returns__`` is that answer: the type as C++ spelled it - a typedef the body
returned under keeps its name, as ``ULong64_t`` does - and ``None`` where the returns
disagree or name a type the translation cannot work out, which is no one type at all.
"""

from __future__ import annotations

from pycxx import translate


def carried(source: str) -> str | None:
    """What a translation answers for the last function it writes."""
    return _carried(source)


def _carried(source: str) -> str | None:
    after = translate(source)
    for line in after.splitlines():
        _name, _, value = line.partition(".__cxx_returns__ = ")
        if _:
            return eval(value)
    return None


def test_a_lambda_deduces_the_type_of_the_one_expression_it_returns() -> None:
    source = "void f() { auto l = [](unsigned long long e) { return e + 100; }; }"
    assert carried(source) == "unsigned long long"


def test_a_returned_typedef_keeps_the_name_it_was_written_with() -> None:
    """``ULong64_t`` is what a ROOT column's type is called, though it is a
    ``unsigned long long`` - the spelling a header gave it is the one ROOT prints, and
    the convolution of it with an ``int`` is still that same type, spelling and all."""
    source = "void f() { auto l = [](std::size_t e) { return e + 100; }; }"
    assert carried(source) == "std::size_t"


def test_a_declared_return_type_is_the_one_carried() -> None:
    source = "void f() { auto l = [](int e) -> float { return e; }; }"
    assert carried(source) == "float"


def test_returns_that_disagree_carry_no_type_at_all() -> None:
    source = "void f(int n) { auto l = [](int e) { if (e) return 1; return 2.0; }; }"
    assert carried(source) is None


def test_a_return_the_translation_cannot_name_carries_no_type() -> None:
    source = "void f() { auto l = [] { return g(); }; }"
    assert carried(source) is None


def test_a_returned_reference_is_the_type_of_the_value_and_not_the_reference() -> None:
    """A reference is how a function *hands back* its answer; the type is the value's."""
    source = "void f() { auto l = [](int e) -> const std::size_t & { return e; }; }"
    assert carried(source) == "std::size_t"


def test_a_function_with_a_body_carries_its_return_type_too() -> None:
    """Not only a lambda: a macro's own function is asked the same question."""
    assert carried("std::size_t g() { return 1; }") == "std::size_t"
